// Copyright: Fushi & Hayaki contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

//! Unified Fushi/Hayaki RWKV-7 immediate-recall inference library.
//!
//! Supports `Big` (`sm99`, 2.76M params), `Small` (`sm56`, 331K params), and
//! `Tiny` (`sm130io`) on a single shared engine with full journaled incremental
//! `append`/`unappend`, lossless streaming snapshots, Apple Accelerate AMX
//! GEMM + vForce, and ARM64 NEON WKV kernels.

mod features;
mod kernels;
mod net;
mod slots;
mod weights;

use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};

pub use kernels::EngineVariant;
pub use net::Model;

/// Maximum bytes kept in the undo journal (~600 Small entries or ~120 Big entries).
pub const JOURNAL_MAX_BYTES: usize = 32 << 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StatePrecision {
    #[default]
    F32,
    Int8,
    Int4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    Large,
    Small,
}

impl ModelKind {
    pub fn default_precision(self) -> StatePrecision {
        match self {
            Self::Large => StatePrecision::Int8,
            Self::Small => StatePrecision::Int4,
        }
    }

    pub fn supports(self, precision: StatePrecision) -> bool {
        !(self == Self::Large && precision == StatePrecision::Int4)
    }
}

#[derive(Debug, Clone)]
pub struct ReviewInput {
    pub card_id: i64,
    pub note_id: Option<i64>,
    pub deck_id: Option<i64>,
    pub preset_id: Option<i64>,
    pub is_query: bool,
    pub ease: Option<u8>,
    pub duration_millis: Option<i64>,
    pub card_type: Option<i64>,
    pub day_offset: Option<i64>,
    pub current_elapsed_days: Option<i64>,
    pub current_elapsed_seconds: Option<i64>,
}

#[derive(Debug, Clone, Default)]
pub struct RwkvStats {
    pub reviews: i64,
    pub cards: usize,
    pub notes: usize,
    pub decks: usize,
    pub presets: usize,
    pub card_state_bytes: usize,
    pub note_state_bytes: usize,
    pub shared_state_bytes: usize,
    pub feature_state_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RwkvError {
    Input(String),
    Data(String),
    Poisoned,
    Unsupported(String),
}

impl std::fmt::Display for RwkvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(msg) => write!(f, "invalid input: {msg}"),
            Self::Data(msg) => write!(f, "invalid data: {msg}"),
            Self::Poisoned => write!(
                f,
                "runtime state is unusable after an earlier panic; reset or restore a snapshot"
            ),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
        }
    }
}

impl std::error::Error for RwkvError {}

impl From<io::Error> for RwkvError {
    fn from(error: io::Error) -> Self {
        Self::Data(error.to_string())
    }
}

pub struct RwkvRuntime {
    inference: net::UnifiedInference,
    kind: ModelKind,
    pool: Option<rayon::ThreadPool>,
    poisoned: bool,
    journal: Vec<(u64, i64, net::UndoEntry)>,
    journal_bytes: usize,
}

impl RwkvRuntime {
    pub fn new(
        model: &Model,
        precision: StatePrecision,
        threads: usize,
    ) -> Result<Self, RwkvError> {
        Self::with_variant(model, precision, threads, EngineVariant::default())
    }

    /// Creates a runtime pinned to a specific optimization tier (for A/B/C benchmarks).
    pub fn with_variant(
        model: &Model,
        precision: StatePrecision,
        threads: usize,
        variant: EngineVariant,
    ) -> Result<Self, RwkvError> {
        if !model.kind().supports(precision) {
            return Err(RwkvError::Input(format!(
                "{:?} model does not support {precision:?} state (use int8)",
                model.kind()
            )));
        }
        let pool = if threads == 0 {
            None
        } else {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .thread_name(|i| format!("fushi-rwkv-{i}"))
                    .build()
                    .map_err(|e| RwkvError::Data(format!("thread pool: {e}")))?,
            )
        };
        Ok(Self {
            inference: net::UnifiedInference::new(model, precision, variant),
            kind: model.kind(),
            pool,
            poisoned: false,
            journal: Vec::new(),
            journal_bytes: 0,
        })
    }

    pub fn set_variant(&mut self, variant: EngineVariant) {
        self.inference.set_variant(variant);
    }

    pub fn precision(&self) -> StatePrecision {
        self.inference.precision()
    }

    pub fn model_kind(&self) -> ModelKind {
        self.kind
    }

    pub fn last_day_offset(&self) -> Option<i64> {
        self.inference.last_day_offset()
    }

    pub fn journal_len(&self) -> usize {
        self.journal.len()
    }

    #[doc(hidden)]
    pub fn state_peaks(&self) -> [f32; 5] {
        std::array::from_fn(|s| self.inference.stream_peak(s))
    }

    pub fn replay(
        &mut self,
        reviews: &[ReviewInput],
        record_predictions: bool,
    ) -> Result<Vec<(usize, f32)>, RwkvError> {
        if self.poisoned {
            return Err(RwkvError::Poisoned);
        }
        let mut last_day = self.inference.last_day_offset();
        let mut inputs = Vec::with_capacity(reviews.len());
        for (index, review) in reviews.iter().enumerate() {
            let mut input = review.clone();
            input.is_query = false;
            if input.ease.is_some() {
                validate_answer(&input, last_day)
                    .map_err(|m| RwkvError::Input(format!("review {index}: {m}")))?;
                last_day = input.day_offset;
            }
            inputs.push(input);
        }
        self.clear_journal();
        let Self {
            inference,
            pool,
            poisoned,
            ..
        } = self;
        match catch_unwind(AssertUnwindSafe(|| {
            install(pool, || inference.replay(&inputs, record_predictions))
        })) {
            Ok(res) => Ok(res),
            Err(panic) => {
                *poisoned = true;
                std::panic::resume_unwind(panic)
            }
        }
    }

    pub fn query(&mut self, queries: &[ReviewInput]) -> Result<Vec<f32>, RwkvError> {
        if self.poisoned {
            return Err(RwkvError::Poisoned);
        }
        let last_day = self.inference.last_day_offset();
        let mut out = vec![f32::NAN; queries.len()];
        let mut valid_rows = Vec::with_capacity(queries.len());
        let mut inputs = Vec::with_capacity(queries.len());
        for (index, query) in queries.iter().enumerate() {
            if !query_is_valid(query, last_day) {
                continue;
            }
            let mut input = query.clone();
            input.is_query = true;
            input.ease = None;
            input.duration_millis = None;
            valid_rows.push(index);
            inputs.push(input);
        }
        if inputs.is_empty() {
            return Ok(out);
        }
        let Self {
            inference,
            pool,
            poisoned,
            ..
        } = self;
        let values = match catch_unwind(AssertUnwindSafe(|| {
            install(pool, || inference.query(&inputs))
        })) {
            Ok(v) => v,
            Err(panic) => {
                *poisoned = true;
                std::panic::resume_unwind(panic)
            }
        };
        for (row, value) in valid_rows.into_iter().zip(values) {
            if value.is_finite() && (0.0..=1.0).contains(&value) {
                out[row] = value;
            }
        }
        Ok(out)
    }

    /// Appends answered reviews incrementally with full undo journaling —
    /// now supported for ALL models (`Big`, `Small`, and `Tiny`)!
    pub fn append(
        &mut self,
        reviews: &[ReviewInput],
        tags: &[u64],
        ats: &[i64],
    ) -> Result<(), RwkvError> {
        if self.poisoned {
            return Err(RwkvError::Poisoned);
        }
        if tags.len() != reviews.len() || ats.len() != reviews.len() {
            return Err(RwkvError::Input(
                "tags / ats and reviews differ in length".into(),
            ));
        }
        let mut last_at = self.journal.last().map_or(i64::MIN, |e| e.1);
        for (i, &at) in ats.iter().enumerate() {
            if at < last_at {
                return Err(RwkvError::Input(format!(
                    "review {i}: at {at} is before the journal's last {last_at}"
                )));
            }
            last_at = at;
        }
        let mut last_day = self.inference.last_day_offset();
        let mut inputs = Vec::with_capacity(reviews.len());
        for (i, review) in reviews.iter().enumerate() {
            let mut input = review.clone();
            input.is_query = false;
            if input.ease.is_none() {
                return Err(RwkvError::Input(format!("review {i}: no rating")));
            }
            validate_answer(&input, last_day)
                .map_err(|m| RwkvError::Input(format!("review {i}: {m}")))?;
            last_day = input.day_offset;
            inputs.push(input);
        }
        let Self {
            inference,
            pool,
            poisoned,
            journal,
            journal_bytes,
            ..
        } = self;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            install(pool, || {
                for ((input, &tag), &at) in inputs.iter().zip(tags).zip(ats) {
                    let undo = inference.append_journaled(input);
                    *journal_bytes += undo.bytes();
                    journal.push((tag, at, undo));
                    trim_journal(journal, journal_bytes);
                }
            })
        }));
        match outcome {
            Ok(()) => Ok(()),
            Err(panic) => {
                *poisoned = true;
                std::panic::resume_unwind(panic)
            }
        }
    }

    pub fn unappend(&mut self, tag: u64) -> Result<bool, RwkvError> {
        if self.poisoned {
            return Err(RwkvError::Poisoned);
        }
        if self.journal.last().map(|e| e.0) != Some(tag) {
            return Ok(false);
        }
        let (_, _, undo) = self.journal.pop().unwrap();
        self.journal_bytes -= undo.bytes();
        self.inference.rewind(undo);
        Ok(true)
    }

    pub fn snapshot(&self) -> Result<Vec<u8>, RwkvError> {
        if self.poisoned {
            return Err(RwkvError::Poisoned);
        }
        Ok(self.inference.snapshot())
    }

    pub fn write_snapshot(&self, out: &mut impl io::Write) -> Result<(), RwkvError> {
        if self.poisoned {
            return Err(RwkvError::Poisoned);
        }
        self.inference.write_snapshot(out)?;
        Ok(())
    }

    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), RwkvError> {
        self.read_snapshot(&mut io::Cursor::new(bytes), bytes.len() as u64)
    }

    pub fn read_snapshot(&mut self, input: &mut impl io::Read, len: u64) -> Result<(), RwkvError> {
        self.inference.read_snapshot(input, len)?;
        self.poisoned = false;
        self.clear_journal();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.inference.reset();
        self.poisoned = false;
        self.clear_journal();
    }

    pub fn stats(&self) -> RwkvStats {
        self.inference.stats()
    }

    fn clear_journal(&mut self) {
        self.journal.clear();
        self.journal_bytes = 0;
    }
}

fn trim_journal(journal: &mut Vec<(u64, i64, net::UndoEntry)>, journal_bytes: &mut usize) {
    let mut drop = 0;
    while drop < journal.len() && *journal_bytes > JOURNAL_MAX_BYTES {
        *journal_bytes -= journal[drop].2.bytes();
        drop += 1;
    }
    if drop > 0 {
        journal.drain(..drop);
    }
}

fn install<R: Send>(pool: &Option<rayon::ThreadPool>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

fn validate_answer(input: &ReviewInput, last_day: Option<i64>) -> Result<(), String> {
    if let Some(ease) = input.ease {
        if !(1..=4).contains(&ease) {
            return Err(format!("ease must be 1..=4, got {ease}"));
        }
    }
    let Some(day) = input.day_offset else {
        return Err("missing day_offset".into());
    };
    if let Some(last) = last_day {
        if day < last {
            return Err(format!("day_offset {day} is before previous {last}"));
        }
    }
    if let Some(d) = input.current_elapsed_days {
        if d < -1 {
            return Err(format!("current_elapsed_days {d} < -1"));
        }
    }
    if let Some(s) = input.current_elapsed_seconds {
        if s < -1 {
            return Err(format!("current_elapsed_seconds {s} < -1"));
        }
    }
    if let Some(ms) = input.duration_millis {
        if ms < 0 {
            return Err(format!("negative duration_millis {ms}"));
        }
    }
    if let Some(ct) = input.card_type {
        if !(0..=5).contains(&ct) {
            return Err(format!("card_type must be 0..=5, got {ct}"));
        }
    }
    Ok(())
}

fn query_is_valid(query: &ReviewInput, last_day: Option<i64>) -> bool {
    let Some(day) = query.day_offset else {
        return false;
    };
    if let Some(last) = last_day {
        if day < last {
            return false;
        }
    }
    if query.current_elapsed_days.is_some_and(|d| d < -1)
        || query.current_elapsed_seconds.is_some_and(|s| s < -1)
    {
        return false;
    }
    true
}
