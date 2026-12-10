// Copyright: Fushi & Hayaki contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

//! Compact 92-feature builder, Torch MT19937 ID-code generator, undo
//! checkpointing, and bounded binary readers/writers (`ARWKVPROCSTATE2`).

use std::collections::HashMap;
use std::io;

use crate::ReviewInput;

pub(crate) const CARD_FEATURES: usize = 92;
pub(crate) const ID_PLACEHOLDER: i64 = 314_159_265_358_979_323;
const ID_SPLIT: u64 = 4;
const SECONDS_PER_DAY: i64 = 86_400;
const DAY_OFFSET_ENCODE_PERIODS: [f32; 7] = [3.0, 7.0, 30.0, 100.0, 365.0, 3650.0, 36500.0];

const ELAPSED_DAYS_MEAN: f32 = 1.51;
const ELAPSED_DAYS_STD: f32 = 1.62;
const ELAPSED_DAYS_CUMULATIVE_MEAN: f32 = 2.14;
const ELAPSED_DAYS_CUMULATIVE_STD: f32 = 2.25;
const ELAPSED_SECONDS_MEAN: f32 = 9.96;
const ELAPSED_SECONDS_STD: f32 = 5.21;
const ELAPSED_SECONDS_CUMULATIVE_MEAN: f32 = 10.86;
const ELAPSED_SECONDS_CUMULATIVE_STD: f32 = 5.8;
const DURATION_MEAN: f32 = 8.9;
const DURATION_STD: f32 = 1.07;
const DIFF_NEW_CARDS_MEAN: f32 = 2.945;
const DIFF_NEW_CARDS_STD: f32 = 2.011;
const DIFF_REVIEWS_MEAN: f32 = 4.64;
const DIFF_REVIEWS_STD: f32 = 2.59;
const CUM_NEW_CARDS_TODAY_MEAN: f32 = 2.55;
const CUM_NEW_CARDS_TODAY_STD: f32 = 1.41;
const CUM_REVIEWS_TODAY_MEAN: f32 = 4.59;
const CUM_REVIEWS_TODAY_STD: f32 = 1.30;

const TORCH_ID_RNG_STATE_LEN: usize = 624;
const TORCH_ID_RNG_INITIAL_INDEX: usize = 4;
const TORCH_ID_RNG_INITIAL_STATE: [u32; TORCH_ID_RNG_STATE_LEN] = [
    1682285388, 1851481669, 966820414, 1804407443, 3932621889, 3075156175, 1736360318, 934395819,
    4040256764, 1428315994, 3735821200, 3330369387, 3669296551, 4124277305, 1875917743, 3028165727,
    2848364260, 455193708, 1084726271, 4219366876, 4052358395, 3170678824, 468221764, 161941628,
    2640816207, 267628614, 4070986878, 1225344559, 697494497, 1246641310, 1864086393, 2343787891,
    956379933, 132227689, 1804503562, 801719826, 2866035087, 3697914572, 3618475839, 3714856595,
    3045796150, 2653947806, 695225985, 3299305861, 2299901543, 282374836, 2677848525, 308337505,
    1649403860, 3241582120, 1641323885, 211358346, 1648589179, 3479631618, 11568893, 2867282711,
    4042451176, 611732436, 3506334995, 3562753239, 1234760878, 2196749548, 3668376444, 2428528228,
    631426791, 4017895429, 3026146201, 4191008964, 1932380089, 3380014424, 3547882387, 3952077360,
    386896944, 3997977197, 1529608344, 4132999748, 2534739147, 4182207012, 1114211877, 2611407325,
    442230326, 2804113464, 4095607840, 2203942301, 3208806807, 4217725735, 851085756, 3111179814,
    2893561443, 1737762208, 3364884061, 3768266261, 1951940754, 1219713113, 661792618, 2429297141,
    2854706310, 2555881125, 1720186105, 2231784162, 1816231541, 2459472524, 2303395945, 2802874606,
    164142194, 3722278385, 965390944, 1789460144, 2277056390, 2785283897, 557026319, 1822107998,
    2156805627, 1809760430, 751565145, 1320417968, 760565420, 3675458714, 266229863, 3071308558,
    2588875244, 520697952, 404211066, 3757472951, 1592302302, 1301622844, 283875151, 2264576214,
    1513690933, 3186056547, 503942925, 3452110716, 4068977508, 1386120901, 35467672, 3736425491,
    3479928582, 4057588406, 1156892529, 2666030005, 1947426597, 1513426209, 2298519457, 951648,
    2662765076, 1819076585, 991609795, 3445620136, 4263402744, 683674655, 125305024, 400363870,
    4175058246, 345274265, 1393354662, 4168368724, 1992205233, 333760424, 430638818, 2038831240,
    2393249574, 2277698148, 3834699795, 854369076, 1949138442, 879235983, 2687356990, 74489205,
    675756224, 1108887942, 3850167999, 3202550759, 346927610, 1219004248, 1933710611, 4232192948,
    127380890, 3413854308, 4259402585, 1947897797, 2281478841, 1250526173, 3584776535, 3962965149,
    2436415337, 3700599595, 2305091483, 441956968, 98602741, 1004357398, 2171103081, 3555585131,
    25494344, 474746862, 2168816300, 1445677778, 2762834911, 167135277, 1609410667, 342499195,
    2658948465, 96705736, 307223780, 2817802860, 1095652744, 1458155099, 2129035584, 3380124286,
    4277476542, 3149780470, 201762377, 3878283276, 2943856629, 1484419446, 536631262, 3610340050,
    2021510328, 405479479, 126321448, 112807861, 206360937, 2329863092, 2176182667, 761094335,
    3055987424, 3047673301, 1636351146, 730123282, 1603106892, 3241403281, 64478013, 2355203790,
    3571782552, 1977824032, 3103684787, 1440206087, 3529256035, 4029036380, 1727403531, 2250763223,
    2609572110, 301200603, 2499812360, 1079194345, 1873534699, 592458645, 3367330921, 2157823439,
    2377315769, 2124247689, 3501423240, 44290279, 2658883840, 3187367635, 2223108434, 621774141,
    2862251779, 58506969, 1447924885, 3417741267, 3295650570, 2061828420, 656716143, 722185440,
    2516683235, 2575345773, 2104327887, 3735805058, 1317382073, 297471524, 1841093725, 3008896502,
    106767431, 125566800, 2298510351, 1201930425, 907367885, 3447227635, 647146338, 926864998,
    673001384, 2537138065, 1291689589, 1065989187, 640479966, 2169443668, 1796563022, 3530758358,
    566177121, 1707919249, 1474913925, 3765619977, 3740101935, 3130400739, 2400651968, 1474401929,
    526695285, 943720479, 874038331, 330689749, 3219805999, 3116943707, 2803955215, 2165155639,
    4244261781, 2888630181, 252759016, 3783988093, 1530768853, 2944465398, 303528941, 3002511155,
    2323759006, 3019190001, 2122243812, 1121230145, 1730608278, 741152631, 1508537030, 3728973132,
    3150372859, 1696219691, 580153578, 2686308765, 1065154441, 582354200, 1629450702, 3804950383,
    1377430830, 3231855250, 716684766, 2347913152, 3723768936, 3995049093, 1640930380, 2518706901,
    3418463630, 541497465, 3219798303, 1706475941, 306647767, 1641899345, 1570832171, 1052204431,
    3913625992, 215023677, 1412164449, 110620318, 1060606607, 702131657, 1847887127, 209232170,
    3730056702, 1139625814, 1887242045, 3850643319, 3750397920, 2071715462, 3479548451, 1555884857,
    4190680751, 1832210452, 2962479459, 3822065681, 4014873921, 2886096746, 2233784512, 2238930674,
    3655246617, 927454496, 148905975, 1631004036, 96233864, 1481847180, 2120974892, 2577516900,
    1638964877, 1481137923, 1414769434, 3161093534, 112755530, 1764064957, 4190363343, 3887127551,
    1834924570, 83845051, 1194548396, 4079088278, 2045362678, 1769415013, 4005488543, 3853058044,
    3236458945, 2957047901, 1695491053, 3109347023, 1966942432, 1450132000, 2200494752, 608196473,
    3106709220, 4028691397, 1194244113, 3728413990, 3069222360, 3780538931, 2072954337, 3718173202,
    4049735703, 309723989, 3035905309, 1497948243, 1014496292, 3798948403, 2803094444, 342979147,
    1189029508, 1965636522, 3735884288, 851551988, 763723908, 4250649925, 1551115212, 2057541610,
    3495494782, 637069736, 2304408148, 815858117, 2236554473, 1483594123, 1278501755, 2394803515,
    1955783100, 1792990840, 2122870956, 530734808, 3030700278, 723763396, 2270626039, 2629780941,
    2984465025, 3688570684, 2776316291, 900046415, 2828563145, 1683929076, 3635512397, 2298110775,
    218175329, 1069560764, 2297081356, 2401672963, 1007365472, 421703457, 3609147592, 3680957553,
    2021586893, 3380432468, 3986237638, 1178822340, 3062404559, 1622982873, 3690602096, 2439524694,
    3587851041, 2408352887, 2166555969, 3451949389, 1782985112, 1721002099, 2722187334, 3644256530,
    3166709237, 666319864, 3937101570, 2322768459, 2640925986, 3091708170, 176155768, 2070897063,
    31962327, 1980355715, 1579825601, 2980116859, 1296346288, 3253021476, 1566345931, 1333641409,
    1466299323, 3535059214, 3755906045, 2436710697, 2624047850, 2773027064, 2735441585, 2397006833,
    2403155593, 2322419556, 3211067371, 2902277310, 855808633, 2088710794, 2365540733, 3598761409,
    96395577, 2793454657, 293134636, 997092999, 1516229869, 3830922510, 1456537668, 2543557055,
    2250567838, 47738566, 3310116596, 429974987, 2597497913, 3570401473, 3554123533, 3733732981,
    65117535, 89824483, 467063829, 2980094347, 459068879, 288615762, 505566088, 161491799,
    1950807394, 4134005883, 832113435, 383539149, 3289684623, 984364633, 3767074980, 349818067,
    3687375566, 2799114350, 945518296, 1410152104, 3876984338, 2571021970, 3352118476, 4178487553,
    1203153759, 611118555, 3259506420, 2891465405, 3445709652, 3949641380, 2875186838, 2779811328,
    2510853343, 4275646002, 2491038814, 2422179298, 1650323772, 3000898162, 3627492445, 1678944205,
    4261066493, 2595842431, 3948513109, 2750405154, 2564814475, 2584030305, 2613484438, 3805313548,
    3123055455, 1702940891, 1364814166, 3578222670, 1736412364, 2853289958, 182827375, 3335617072,
    3347856282, 771668471, 2881257662, 1618901303, 2911271774, 2283475553, 1640165049, 3561675959,
    384011161, 1071788681, 2189107920, 2737255457, 1011242690, 1067383324, 2768630076, 35989731,
    3477113433, 3502877655, 3126304174, 2125983443, 1065189709, 3085270280, 2313355736, 2406873069,
    1095216321, 1458394816, 1881192803, 2616673852, 425572748, 1377770342, 4183972521, 154875079,
    1436212463, 1213363850, 2416318273, 3309606622, 3757797616, 936646994, 3996477797, 836380753,
    1177367651, 2904456246, 600155443, 2732456183, 2305820104, 1912638872, 271951098, 119535942,
];

/// Consolidated per-card bookkeeping (replaces 6 separate HashMaps for 6x fewer
/// probes and dramatically smaller heap footprint).
#[derive(Clone, Copy, Default)]
struct CardEntry {
    last_new_cards: i64,
    last_i: i64,
    first_day_offset: i64,
    elapsed_days_cum: i64,
    elapsed_seconds_cum: i64,
}

#[derive(Clone, Copy)]
struct IdEncoding {
    len: u8,
    vals: [f32; 12],
}

impl IdEncoding {
    #[inline]
    fn as_slice(&self) -> &[f32] {
        &self.vals[..self.len as usize]
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum IdKind {
    Card,
    Note,
    Deck,
    Preset,
}

fn id_encoding_dim(kind: IdKind) -> usize {
    match kind {
        IdKind::Card | IdKind::Note => 12,
        IdKind::Deck | IdKind::Preset => 8,
    }
}

impl IdKind {
    fn cache_code(self) -> u8 {
        match self {
            Self::Card => 0,
            Self::Note => 1,
            Self::Deck => 2,
            Self::Preset => 3,
        }
    }

    fn from_cache_code(code: u8) -> io::Result<Self> {
        match code {
            0 => Ok(Self::Card),
            1 => Ok(Self::Note),
            2 => Ok(Self::Deck),
            3 => Ok(Self::Preset),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid RWKV id kind",
            )),
        }
    }
}

pub(crate) struct FeatureUndo {
    card: i64,
    scalars: (Option<i64>, Option<i64>, i64, i64, i64, i64),
    prior_card: Option<CardEntry>,
    new_ids: Vec<(IdKind, i64)>,
    rng_before: Option<TorchIdRng>,
    rng_after: Option<TorchIdRng>,
}

pub(crate) struct FeatureState {
    pub first_day_offset: Option<i64>,
    pub previous_day_offset: Option<i64>,
    cards: HashMap<i64, CardEntry>,
    today: i64,
    today_reviews: i64,
    today_new_cards: i64,
    id_encodings: HashMap<(IdKind, i64), IdEncoding>,
    id_rng: TorchIdRng,
    pub review_index: i64,
}

impl Default for FeatureState {
    fn default() -> Self {
        Self {
            first_day_offset: None,
            previous_day_offset: None,
            cards: HashMap::new(),
            today: -1,
            today_reviews: 0,
            today_new_cards: 0,
            id_encodings: HashMap::new(),
            id_rng: TorchIdRng::default(),
            review_index: 0,
        }
    }
}

impl FeatureState {
    /// Writes the 92 model features directly into `out[..92]` (zero heap alloc).
    pub fn write_features_into(&mut self, input: &ReviewInput, out: &mut [f32]) {
        debug_assert_eq!(out.len(), CARD_FEATURES);
        let es = elapsed_seconds(input);
        let ed = elapsed_days(input, es);
        let card = self.cards.get(&input.card_id).copied();

        let ed_cum = card.map_or(0, |c| c.elapsed_days_cum).saturating_add(ed);
        let es_cum = card.map_or(0, |c| c.elapsed_seconds_cum).saturating_add(es);

        let raw_day_offset = input.day_offset.unwrap_or(0);
        let day_offset = self
            .first_day_offset
            .map_or(0, |first| raw_day_offset - first);
        let day_offset_first = card.map_or(day_offset, |c| c.first_day_offset);
        let previous_day_offset = self.previous_day_offset.unwrap_or(0);
        let diff_new_cards = card.map_or(0, |c| self.cards.len() as i64 - c.last_new_cards);
        let diff_reviews = card.map_or(0, |c| (self.review_index - c.last_i - 1).max(0));

        let (mut today_new_cards, mut today_reviews) = if day_offset != self.today {
            (0, -1)
        } else {
            (self.today_new_cards, self.today_reviews)
        };
        today_reviews += 1;
        if card.is_none() {
            today_new_cards += 1;
        }

        out[0] = scale_elapsed_days(ed);
        out[1] = scale_elapsed_days_cumulative(ed_cum);
        out[2] = scale_elapsed_seconds(es);
        let (s_es, c_es) = cyclic_sin_cos(es, SECONDS_PER_DAY);
        out[3] = s_es;
        out[4] = c_es;
        out[5] = scale_elapsed_seconds_cumulative(es_cum);
        let (s_esc, c_esc) = cyclic_sin_cos(es_cum, SECONDS_PER_DAY);
        out[6] = s_esc;
        out[7] = c_esc;
        out[8] = scaled_duration(input);

        let rating = input.ease.unwrap_or(0);
        for ease in 1..=4u8 {
            out[8 + ease as usize] = if !input.is_query && rating == ease {
                1.0
            } else {
                0.0
            };
        }

        let note_id = input.note_id.unwrap_or(ID_PLACEHOLDER + input.card_id);
        let deck_id = input.deck_id.unwrap_or(ID_PLACEHOLDER);
        let preset_id = input.preset_id.unwrap_or(ID_PLACEHOLDER);
        out[13] = if input.note_id.is_none() { 1.0 } else { 0.0 };
        out[14] = if input.deck_id.is_none() { 1.0 } else { 0.0 };
        out[15] = if input.preset_id.is_none() { 1.0 } else { 0.0 };
        out[16] = scale_day_offset_diff(day_offset - previous_day_offset);
        out[17] = ((day_offset.rem_euclid(7) as f32) - 3.0) / 3.0;
        out[18] = scale_diff_new_cards(diff_new_cards);
        out[19] = scale_diff_reviews(diff_reviews);
        out[20] = scale_cum_new_cards_today(today_new_cards);
        out[21] = scale_cum_reviews_today(today_reviews);
        out[22] = if input.is_query {
            0.0
        } else {
            scale_state(input.card_type.unwrap_or(0))
        };
        out[23] = if input.is_query { 1.0 } else { 0.0 };

        let mut at = 24;
        for (kind, id) in [
            (IdKind::Card, input.card_id),
            (IdKind::Note, note_id),
            (IdKind::Deck, deck_id),
            (IdKind::Preset, preset_id),
        ] {
            let dim = id_encoding_dim(kind);
            let enc = self
                .id_encodings
                .entry((kind, id))
                .or_insert_with(|| self.id_rng.encoding(dim));
            out[at..at + dim].copy_from_slice(enc.as_slice());
            at += dim;
        }
        for period in DAY_OFFSET_ENCODE_PERIODS {
            let phase = 2.0 * std::f32::consts::PI / period;
            let day = day_offset.rem_euclid(period as i64) as f32;
            let first_day = day_offset_first.rem_euclid(period as i64) as f32;
            let (ds, dc) = (phase * day).sin_cos();
            let (fs, fc) = (phase * first_day).sin_cos();
            out[at] = ds;
            out[at + 1] = dc;
            out[at + 2] = fs;
            out[at + 3] = fc;
            at += 4;
        }
        debug_assert_eq!(at, CARD_FEATURES);
    }

    pub fn store_review(&mut self, input: &ReviewInput) {
        let es = elapsed_seconds(input);
        let ed = elapsed_days(input, es);
        let raw_day_offset = input.day_offset.unwrap_or(0);
        let day_offset = self
            .first_day_offset
            .map_or(0, |first| raw_day_offset - first);
        if self.first_day_offset.is_none() {
            self.first_day_offset = Some(raw_day_offset);
        }

        if day_offset != self.today {
            self.today = day_offset;
            self.today_new_cards = 0;
            self.today_reviews = -1;
        }
        self.today_reviews += 1;

        let is_new = !self.cards.contains_key(&input.card_id);
        if is_new {
            self.today_new_cards += 1;
        }
        let new_count = (self.cards.len() + usize::from(is_new)) as i64;
        let review_index = self.review_index;
        let entry = self.cards.entry(input.card_id).or_insert(CardEntry {
            last_new_cards: new_count,
            last_i: review_index,
            first_day_offset: day_offset,
            elapsed_days_cum: 0,
            elapsed_seconds_cum: 0,
        });
        entry.elapsed_days_cum = entry.elapsed_days_cum.saturating_add(ed);
        entry.elapsed_seconds_cum = entry.elapsed_seconds_cum.saturating_add(es);
        entry.last_i = review_index;
        entry.last_new_cards = new_count;

        self.previous_day_offset = Some(day_offset);
        self.review_index += 1;
    }

    pub fn checkpoint(&self, input: &ReviewInput) -> FeatureUndo {
        let card = input.card_id;
        let ids = [
            (IdKind::Card, card),
            (IdKind::Note, input.note_id.unwrap_or(ID_PLACEHOLDER + card)),
            (IdKind::Deck, input.deck_id.unwrap_or(ID_PLACEHOLDER)),
            (IdKind::Preset, input.preset_id.unwrap_or(ID_PLACEHOLDER)),
        ];
        let new_ids: Vec<(IdKind, i64)> = ids
            .into_iter()
            .filter(|k| !self.id_encodings.contains_key(k))
            .collect();
        FeatureUndo {
            card,
            scalars: (
                self.first_day_offset,
                self.previous_day_offset,
                self.today,
                self.today_reviews,
                self.today_new_cards,
                self.review_index,
            ),
            prior_card: self.cards.get(&card).copied(),
            rng_before: (!new_ids.is_empty()).then(|| self.id_rng.clone()),
            rng_after: None,
            new_ids,
        }
    }

    pub fn seal(&self, undo: &mut FeatureUndo) {
        if undo.rng_before.is_some() {
            undo.rng_after = Some(self.id_rng.clone());
        }
    }

    pub fn rewind(&mut self, undo: FeatureUndo) {
        (
            self.first_day_offset,
            self.previous_day_offset,
            self.today,
            self.today_reviews,
            self.today_new_cards,
            self.review_index,
        ) = undo.scalars;
        match undo.prior_card {
            Some(entry) => {
                self.cards.insert(undo.card, entry);
            }
            None => {
                self.cards.remove(&undo.card);
            }
        }
        if let (Some(before), Some(after)) = (undo.rng_before, undo.rng_after) {
            if self.id_rng.same_position(&after) {
                for key in &undo.new_ids {
                    self.id_encodings.remove(key);
                }
                self.id_rng = before;
            }
        }
    }

    pub fn cache_state_len(&self) -> usize {
        let n = self.cards.len();
        opt_i64_len(self.first_day_offset)
            + opt_i64_len(self.previous_day_offset)
            + (4 + 8 * n) // card_set
            + 5 * (4 + 16 * n) // 5 per-card maps
            + 4 * 8 // today, today_reviews, today_new_cards, review_index
            + 4
            + self
                .id_encodings
                .values()
                .map(|e| 1 + 8 + 4 + 4 * e.len as usize)
                .sum::<usize>()
            + self.id_rng.cache_state_len()
    }

    pub fn write_cache_state_to<W: io::Write>(&self, out: &mut W) -> io::Result<()> {
        write_opt_i64(out, self.first_day_offset)?;
        write_opt_i64(out, self.previous_day_offset)?;
        let mut ids: Vec<i64> = self.cards.keys().copied().collect();
        ids.sort_unstable();
        write_u32(out, ids.len())?;
        for &id in &ids {
            out.write_all(&id.to_le_bytes())?;
        }
        let write_map = |out: &mut W, f: fn(&CardEntry) -> i64| -> io::Result<()> {
            write_u32(out, ids.len())?;
            for &id in &ids {
                out.write_all(&id.to_le_bytes())?;
                out.write_all(&f(&self.cards[&id]).to_le_bytes())?;
            }
            Ok(())
        };
        write_map(out, |c| c.last_new_cards)?;
        write_map(out, |c| c.last_i)?;
        out.write_all(&self.today.to_le_bytes())?;
        out.write_all(&self.today_reviews.to_le_bytes())?;
        out.write_all(&self.today_new_cards.to_le_bytes())?;
        write_map(out, |c| c.first_day_offset)?;
        write_map(out, |c| c.elapsed_days_cum)?;
        write_map(out, |c| c.elapsed_seconds_cum)?;
        out.write_all(&self.review_index.to_le_bytes())?;

        let mut encs: Vec<_> = self.id_encodings.iter().collect();
        encs.sort_unstable_by_key(|((k, id), _)| (k.cache_code(), *id));
        write_u32(out, encs.len())?;
        for ((kind, id), enc) in encs {
            out.write_all(&[kind.cache_code()])?;
            out.write_all(&id.to_le_bytes())?;
            let slice = enc.as_slice();
            write_u32(out, slice.len())?;
            for &v in slice {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        self.id_rng.write_cache_state_to(out)
    }

    pub fn read_runtime_feature_state(bytes: &[u8]) -> io::Result<Self> {
        let mut cursor = Cursor::new(bytes);
        cursor.expect_magic(b"ARWKVPROCSTATE2")?;
        let first_day_offset = cursor.option_i64()?;
        let previous_day_offset = cursor.option_i64()?;

        let card_count = cursor.count(8)?;
        let mut cards = HashMap::with_capacity(card_count);
        for _ in 0..card_count {
            cards.insert(cursor.i64()?, CardEntry::default());
        }
        let read_field = |cursor: &mut Cursor<'_>,
                          cards: &mut HashMap<i64, CardEntry>,
                          f: fn(&mut CardEntry, i64)|
         -> io::Result<()> {
            let count = cursor.count(16)?;
            for _ in 0..count {
                let k = cursor.i64()?;
                let v = cursor.i64()?;
                if let Some(entry) = cards.get_mut(&k) {
                    f(entry, v);
                }
            }
            Ok(())
        };
        read_field(&mut cursor, &mut cards, |c, v| c.last_new_cards = v)?;
        read_field(&mut cursor, &mut cards, |c, v| c.last_i = v)?;
        let today = cursor.i64()?;
        let today_reviews = cursor.i64()?;
        let today_new_cards = cursor.i64()?;
        read_field(&mut cursor, &mut cards, |c, v| c.first_day_offset = v)?;
        read_field(&mut cursor, &mut cards, |c, v| c.elapsed_days_cum = v)?;
        read_field(&mut cursor, &mut cards, |c, v| c.elapsed_seconds_cum = v)?;
        let review_index = cursor.i64()?;

        let enc_count = cursor.count(13)?;
        let mut id_encodings = HashMap::with_capacity(enc_count);
        for _ in 0..enc_count {
            let kind = IdKind::from_cache_code(cursor.u8()?)?;
            let id = cursor.i64()?;
            let dim = id_encoding_dim(kind);
            let len = cursor.u32()? as usize;
            if len != dim {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "damaged RWKV id encoding",
                ));
            }
            let raw = cursor.bytes(len * 4)?;
            let mut vals = [0.0f32; 12];
            for (dst, b) in vals[..dim].iter_mut().zip(raw.chunks_exact(4)) {
                let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                if !v.is_finite() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "non-finite RWKV id encoding",
                    ));
                }
                *dst = v;
            }
            id_encodings.insert(
                (kind, id),
                IdEncoding {
                    len: dim as u8,
                    vals,
                },
            );
        }
        let id_rng = TorchIdRng::read_cache_state(&mut cursor)?;
        // Trailing curve count (always 0 in Hayaki; skip any legacy curves cleanly).
        let curve_count = cursor.count(16)?;
        for _ in 0..curve_count {
            let _cid = cursor.i64()?;
            let n1 = cursor.u32()? as usize;
            cursor.bytes(n1.checked_mul(4).ok_or_else(invalid_data)?)?;
            let n2 = cursor.u32()? as usize;
            cursor.bytes(n2.checked_mul(4).ok_or_else(invalid_data)?)?;
        }
        cursor.expect_end()?;
        Ok(Self {
            first_day_offset,
            previous_day_offset,
            cards,
            today,
            today_reviews,
            today_new_cards,
            id_encodings,
            id_rng,
            review_index,
        })
    }
}

#[derive(Clone)]
struct TorchIdRng {
    state: [u32; TORCH_ID_RNG_STATE_LEN],
    index: usize,
}

impl Default for TorchIdRng {
    fn default() -> Self {
        Self {
            state: TORCH_ID_RNG_INITIAL_STATE,
            index: TORCH_ID_RNG_INITIAL_INDEX,
        }
    }
}

impl TorchIdRng {
    fn same_position(&self, other: &Self) -> bool {
        self.index == other.index && self.state == other.state
    }

    fn encoding(&mut self, dim: usize) -> IdEncoding {
        let mut vals = [0.0f32; 12];
        for v in vals.iter_mut().take(dim) {
            *v = (self.next_u32() as u64 % ID_SPLIT) as f32 - ((ID_SPLIT - 1) as f32 / 2.0);
        }
        IdEncoding {
            len: dim as u8,
            vals,
        }
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= TORCH_ID_RNG_STATE_LEN {
            self.twist();
        }
        let mut value = self.state[self.index];
        self.index += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c_5680;
        value ^= (value << 15) & 0xefc6_0000;
        value ^ (value >> 18)
    }

    fn twist(&mut self) {
        const UPPER_MASK: u32 = 0x8000_0000;
        const LOWER_MASK: u32 = 0x7fff_ffff;
        const MATRIX_A: u32 = 0x9908_b0df;
        for index in 0..TORCH_ID_RNG_STATE_LEN {
            let next = (index + 1) % TORCH_ID_RNG_STATE_LEN;
            let twist = (self.state[index] & UPPER_MASK) | (self.state[next] & LOWER_MASK);
            let mut value = self.state[(index + 397) % TORCH_ID_RNG_STATE_LEN] ^ (twist >> 1);
            if twist & 1 != 0 {
                value ^= MATRIX_A;
            }
            self.state[index] = value;
        }
        self.index = 0;
    }

    fn cache_state_len(&self) -> usize {
        4 + 4 * self.state.len()
    }

    fn write_cache_state_to(&self, out: &mut impl io::Write) -> io::Result<()> {
        write_u32(out, self.index)?;
        for value in self.state {
            out.write_all(&value.to_le_bytes())?;
        }
        Ok(())
    }

    fn read_cache_state(cursor: &mut Cursor<'_>) -> io::Result<Self> {
        let index = cursor.u32()? as usize;
        if index > TORCH_ID_RNG_STATE_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid RWKV id RNG index",
            ));
        }
        let mut state = [0; TORCH_ID_RNG_STATE_LEN];
        for value in &mut state {
            *value = cursor.u32()?;
        }
        Ok(Self { state, index })
    }
}

#[inline]
fn creation_elapsed_is_query_only(input: &ReviewInput) -> bool {
    !input.is_query && input.ease.is_some() && input.card_type == Some(0)
}

#[inline]
fn elapsed_seconds(input: &ReviewInput) -> i64 {
    if creation_elapsed_is_query_only(input) {
        return -1;
    }
    input
        .current_elapsed_seconds
        .or_else(|| input.current_elapsed_days.map(|d| d * SECONDS_PER_DAY))
        .unwrap_or(-1)
}

#[inline]
fn elapsed_days(input: &ReviewInput, es: i64) -> i64 {
    if creation_elapsed_is_query_only(input) {
        return -1;
    }
    input
        .current_elapsed_days
        .unwrap_or(if es >= 0 { es / SECONDS_PER_DAY } else { -1 })
}

#[inline]
fn log_elapsed(x: i64) -> f32 {
    if x == -1 {
        0.0
    } else {
        (1.0 + 1e-5 + x as f32).ln()
    }
}

#[inline]
fn scale_elapsed_days(x: i64) -> f32 {
    (log_elapsed(x) - ELAPSED_DAYS_MEAN) / ELAPSED_DAYS_STD
}
#[inline]
fn scale_elapsed_days_cumulative(x: i64) -> f32 {
    (log_elapsed(x) - ELAPSED_DAYS_CUMULATIVE_MEAN) / ELAPSED_DAYS_CUMULATIVE_STD
}
#[inline]
fn scale_elapsed_seconds(x: i64) -> f32 {
    (log_elapsed(x) - ELAPSED_SECONDS_MEAN) / ELAPSED_SECONDS_STD
}
#[inline]
fn scale_elapsed_seconds_cumulative(x: i64) -> f32 {
    (log_elapsed(x) - ELAPSED_SECONDS_CUMULATIVE_MEAN) / ELAPSED_SECONDS_CUMULATIVE_STD
}
#[inline]
fn scaled_duration(input: &ReviewInput) -> f32 {
    input.duration_millis.map_or(0.0, |m| {
        ((10.0 + m as f32).ln() - DURATION_MEAN) / DURATION_STD
    })
}
#[inline]
fn scale_diff_new_cards(x: i64) -> f32 {
    ((3.0 + x as f32).ln() - DIFF_NEW_CARDS_MEAN) / DIFF_NEW_CARDS_STD
}
#[inline]
fn scale_diff_reviews(x: i64) -> f32 {
    ((3.0 + x as f32).ln() - DIFF_REVIEWS_MEAN) / DIFF_REVIEWS_STD
}
#[inline]
fn scale_cum_new_cards_today(x: i64) -> f32 {
    ((3.0 + x as f32).ln() - CUM_NEW_CARDS_TODAY_MEAN) / CUM_NEW_CARDS_TODAY_STD
}
#[inline]
fn scale_cum_reviews_today(x: i64) -> f32 {
    ((3.0 + x as f32).ln() - CUM_REVIEWS_TODAY_MEAN) / CUM_REVIEWS_TODAY_STD
}
#[inline]
fn scale_state(x: i64) -> f32 {
    x as f32 - 2.0
}
#[inline]
fn scale_day_offset_diff(x: i64) -> f32 {
    (std::f32::consts::E + x as f32).ln().ln()
}
#[inline]
fn cyclic_sin_cos(value: i64, period: i64) -> (f32, f32) {
    ((value.rem_euclid(period) as f32) * (2.0 * std::f32::consts::PI / period as f32)).sin_cos()
}

fn invalid_data() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid RWKV binary data")
}

pub(crate) fn write_u32(out: &mut impl io::Write, value: usize) -> io::Result<()> {
    let value = u32::try_from(value)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "count exceeds u32"))?;
    out.write_all(&value.to_le_bytes())
}

fn opt_i64_len(value: Option<i64>) -> usize {
    if value.is_some() {
        9
    } else {
        1
    }
}

fn write_opt_i64(out: &mut impl io::Write, value: Option<i64>) -> io::Result<()> {
    match value {
        Some(v) => {
            out.write_all(&[1])?;
            out.write_all(&v.to_le_bytes())
        }
        None => out.write_all(&[0]),
    }
}

pub(crate) struct Cursor<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, offset: 0 }
    }

    pub fn expect_magic(&mut self, magic: &[u8]) -> io::Result<()> {
        if self.bytes(magic.len())? != magic {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected file magic",
            ));
        }
        Ok(())
    }

    pub fn expect_end(&self) -> io::Result<()> {
        if self.offset == self.data.len() {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trailing bytes in file",
            ))
        }
    }

    pub fn count(&mut self, entry_bytes: usize) -> io::Result<usize> {
        let count = self.u32()? as usize;
        if count.saturating_mul(entry_bytes) > self.data.len() - self.offset {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "count larger than data",
            ));
        }
        Ok(count)
    }

    pub fn bytes(&mut self, len: usize) -> io::Result<&'a [u8]> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "offset overflow"))?;
        let slice = self
            .data
            .get(self.offset..end)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "file ended early"))?;
        self.offset = end;
        Ok(slice)
    }

    pub fn string(&mut self, len: usize) -> io::Result<String> {
        String::from_utf8(self.bytes(len)?.to_vec())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid utf-8 string"))
    }

    pub fn u8(&mut self) -> io::Result<u8> {
        Ok(self.bytes(1)?[0])
    }

    pub fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }

    pub fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    pub fn i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    pub fn option_i64(&mut self) -> io::Result<Option<i64>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.i64()?)),
            _ => Err(invalid_data()),
        }
    }
}

pub(crate) struct SnapshotReader<'a, R> {
    input: &'a mut R,
    remaining: u64,
    scratch: Vec<u8>,
}

impl<'a, R: io::Read> SnapshotReader<'a, R> {
    pub fn new(input: &'a mut R, len: u64) -> Self {
        Self {
            input,
            remaining: len,
            scratch: Vec::new(),
        }
    }

    pub fn bytes(&mut self, len: usize) -> io::Result<&[u8]> {
        if len as u64 > self.remaining {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "snapshot ended early",
            ));
        }
        self.scratch.resize(len, 0);
        self.input.read_exact(&mut self.scratch)?;
        self.remaining -= len as u64;
        Ok(&self.scratch)
    }

    pub fn expect_magic(&mut self, magic: &[u8]) -> io::Result<()> {
        if self.bytes(magic.len())? != magic {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected snapshot magic",
            ));
        }
        Ok(())
    }

    pub fn u8(&mut self) -> io::Result<u8> {
        Ok(self.bytes(1)?[0])
    }

    pub fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    pub fn i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    pub fn count(&mut self, entry_bytes: usize) -> io::Result<usize> {
        let count = self.u32()? as usize;
        if count as u64 > self.remaining / entry_bytes.max(1) as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "count larger than data",
            ));
        }
        Ok(count)
    }

    pub fn expect_end(&mut self) -> io::Result<()> {
        let mut trailing = [0u8; 1];
        if self.remaining != 0 || self.input.read(&mut trailing)? != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trailing bytes in snapshot",
            ));
        }
        Ok(())
    }
}
