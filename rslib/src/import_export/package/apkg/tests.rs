// Copyright: Ankitects Pty Ltd and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

#![cfg(test)]

use std::collections::BTreeMap;
use std::collections::HashSet;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

use anki_io::read_file;
use anki_proto::import_export::ImportAnkiPackageOptions;
use itertools::Itertools;
use tempfile::TempDir;

use crate::import_export::package::ExportAnkiPackageOptions;
use crate::import_export::package::UpdateCondition;
use crate::media::files::sha1_of_data;
use crate::media::MediaManager;
use crate::prelude::*;
use crate::search::SearchNode;
use crate::tests::open_fs_test_collection;
use crate::tests::DeckAdder;
use crate::tests::NoteAdder;

const SAMPLE_JPG: &str = "sample.jpg";
const SAMPLE_MP3: &str = "sample.mp3";
const SAMPLE_JS: &str = "_sample.js";
const JPG_DATA: &[u8] = b"1";
const MP3_DATA: &[u8] = b"2";
const JS_DATA: &[u8] = b"3";
const EXISTING_MP3_DATA: &[u8] = b"4";

#[test]
fn roundtrip() {
    roundtrip_inner(true);
    roundtrip_inner(false);
}

fn roundtrip_inner(legacy: bool) {
    let (mut src_col, src_tempdir) = open_fs_test_collection("src");
    let (mut target_col, _target_tempdir) = open_fs_test_collection("target");
    let apkg_path = src_tempdir.path().join("test.apkg");

    let (main_deck, sibling_deck) = src_col.add_sample_decks();
    let notetype = src_col.add_sample_notetype();
    let note = src_col.add_sample_note(&main_deck, &sibling_deck, &notetype);
    src_col.add_sample_media();
    target_col.add_conflicting_media();

    src_col
        .export_apkg(
            &apkg_path,
            ExportAnkiPackageOptions {
                with_scheduling: true,
                with_deck_configs: true,
                with_media: true,
                legacy,
            },
            SearchNode::from_deck_name("parent::sample"),
            None,
        )
        .unwrap();
    target_col
        .import_apkg(&apkg_path, ImportAnkiPackageOptions::default())
        .unwrap();

    target_col.assert_decks();
    target_col.assert_notetype(&notetype);
    target_col.assert_note_and_media(&note);

    target_col.undo().unwrap();
    target_col.assert_empty();
}

impl Collection {
    fn add_sample_decks(&mut self) -> (Deck, Deck) {
        let sample = self.add_named_deck("parent\x1fsample");
        self.add_named_deck("parent\x1fsample\x1fchild");
        let siblings = self.add_named_deck("siblings");

        (sample, siblings)
    }

    fn add_named_deck(&mut self, name: &str) -> Deck {
        let mut deck = Deck::new_normal();
        deck.name = NativeDeckName::from_native_str(name);
        self.add_deck(&mut deck).unwrap();
        deck
    }

    fn add_sample_notetype(&mut self) -> Notetype {
        let mut nt = Notetype {
            name: "sample".into(),
            ..Default::default()
        };
        nt.add_field("sample");
        nt.add_template("sample1", "{{sample}}", "<script src=_sample.js></script>");
        nt.add_template("sample2", "{{sample}}2", "");
        self.add_notetype(&mut nt, true).unwrap();
        nt
    }

    fn add_sample_note(
        &mut self,
        main_deck: &Deck,
        sibling_decks: &Deck,
        notetype: &Notetype,
    ) -> Note {
        let mut sample = notetype.new_note();
        sample.fields_mut()[0] = format!("<img src='{SAMPLE_JPG}'> [sound:{SAMPLE_MP3}]");
        sample.tags = vec!["sample".into()];
        self.add_note(&mut sample, main_deck.id).unwrap();

        let card = self
            .storage
            .get_card_by_ordinal(sample.id, 1)
            .unwrap()
            .unwrap();
        self.set_deck(&[card.id], sibling_decks.id).unwrap();

        sample
    }

    fn add_sample_media(&self) {
        self.add_media(&[
            (SAMPLE_JPG, JPG_DATA),
            (SAMPLE_MP3, MP3_DATA),
            (SAMPLE_JS, JS_DATA),
        ]);
    }

    fn add_conflicting_media(&mut self) {
        let mut file = File::create(self.media_folder.join(SAMPLE_MP3)).unwrap();
        file.write_all(EXISTING_MP3_DATA).unwrap();
    }

    fn assert_decks(&mut self) {
        let existing_decks: HashSet<_> = self
            .get_all_deck_names(true)
            .unwrap()
            .into_iter()
            .map(|(_, name)| name)
            .collect();
        for deck in ["parent", "parent::sample", "siblings"] {
            assert!(existing_decks.contains(deck));
        }
        assert!(!existing_decks.contains("parent::sample::child"));
    }

    fn assert_notetype(&mut self, notetype: &Notetype) {
        assert!(self.get_notetype(notetype.id).unwrap().is_some());
    }

    fn assert_note_and_media(&mut self, note: &Note) {
        let sha1 = sha1_of_data(MP3_DATA);
        let new_mp3_name = format!("sample-{}.mp3", hex::encode(sha1));
        let csums = MediaManager::new(&self.media_folder, &self.media_db)
            .unwrap()
            .all_checksums_as_is();

        for (fname, orig_data) in [
            (SAMPLE_JPG, JPG_DATA),
            (SAMPLE_MP3, EXISTING_MP3_DATA),
            (new_mp3_name.as_str(), MP3_DATA),
            (SAMPLE_JS, JS_DATA),
        ] {
            // data should have been copied correctly
            assert_eq!(read_file(self.media_folder.join(fname)).unwrap(), orig_data);
            // and checksums in media db should be valid
            assert_eq!(*csums.get(fname).unwrap(), sha1_of_data(orig_data));
        }

        let imported_note = self.storage.get_note(note.id).unwrap().unwrap();
        assert!(imported_note.fields()[0].contains(&new_mp3_name));
    }

    fn assert_empty(&self) {
        assert!(self.get_all_deck_names(true).unwrap().is_empty());
        assert!(self.storage.get_all_note_ids().unwrap().is_empty());
        assert!(self.storage.get_all_card_ids().unwrap().is_empty());
        assert!(self.storage.all_tags().unwrap().is_empty());
    }
}

fn export_and_reimport_with_fsrs_params(with_scheduling: bool) -> DeckConfig {
    let (mut src_col, src_tempdir) = open_fs_test_collection("src");
    let (mut target_col, _target_tempdir) = open_fs_test_collection("target");
    let apkg_path = src_tempdir.path().join("fsrs.apkg");

    let deck = DeckAdder::new("fsrs-deck")
        .with_config(|c| {
            c.name = "fsrs-config".into();
            c.inner.fsrs_params_4 = vec![0.1; 17];
            c.inner.fsrs_params_5 = vec![0.2; 19];
            c.inner.fsrs_params_6 = vec![0.3; 21];
        })
        .add(&mut src_col);
    NoteAdder::basic(&mut src_col)
        .deck(deck.id)
        .add(&mut src_col);

    src_col
        .export_apkg(
            &apkg_path,
            ExportAnkiPackageOptions {
                with_scheduling,
                with_deck_configs: true,
                with_media: false,
                legacy: false,
            },
            SearchNode::WholeCollection,
            None,
        )
        .unwrap();
    target_col
        .import_apkg(
            &apkg_path,
            ImportAnkiPackageOptions {
                with_scheduling: true,
                with_deck_configs: true,
                ..Default::default()
            },
        )
        .unwrap();

    target_col
        .storage
        .all_deck_config()
        .unwrap()
        .into_iter()
        .find(|c| c.name == "fsrs-config")
        .expect("custom config should have been imported")
}

#[test]
fn fsrs_params_preserved_on_export_with_scheduling() {
    let conf = export_and_reimport_with_fsrs_params(true);
    assert_eq!(conf.inner.fsrs_params_4.len(), 17);
    assert_eq!(conf.inner.fsrs_params_5.len(), 19);
    assert_eq!(conf.inner.fsrs_params_6.len(), 21);
}

#[test]
fn fsrs_params_stripped_on_export_without_scheduling() {
    let conf = export_and_reimport_with_fsrs_params(false);
    assert!(conf.inner.fsrs_params_4.is_empty());
    assert!(conf.inner.fsrs_params_5.is_empty());
    assert!(conf.inner.fsrs_params_6.is_empty());
}

/// A notetype with the fields and templates `{prefix}1` to `{prefix}{count}`.
/// Each template only shows its own field, so notes get one card for each
/// filled field.
fn numbered_notetype(id: i64, prefix: &str, count: usize) -> Notetype {
    let mut nt = Notetype {
        id: NotetypeId(id),
        name: format!("{prefix} {id}"),
        ..Default::default()
    };
    for n in 1..=count {
        nt.add_field(format!("{prefix}{n}"));
        nt.add_template(
            format!("{prefix}{n}"),
            format!("{prefix}{n}: {{{{{prefix}{n}}}}}"),
            "",
        );
    }
    nt
}

/// Writes packages whose notes have every field filled with
/// `{guid} {field name}`.
struct PackageWriter {
    dir: TempDir,
    count: usize,
}

impl PackageWriter {
    fn new() -> Self {
        Self {
            dir: TempDir::new().unwrap(),
            count: 0,
        }
    }

    fn write(&mut self, notetype: &Notetype, guids: &[&str]) -> PathBuf {
        self.write_with_note_ids(notetype, guids, None)
    }

    /// `first_id` is the id of the first note, or [None] for unique ones.
    fn write_with_note_ids(
        &mut self,
        notetype: &Notetype,
        guids: &[&str],
        first_id: Option<i64>,
    ) -> PathBuf {
        self.count += 1;
        let (mut col, _tempdir) = open_fs_test_collection("src");
        let mut notetype = notetype.clone();
        col.add_or_update_notetype_with_existing_id(&mut notetype, false)
            .unwrap();
        for (idx, guid) in guids.iter().enumerate() {
            let mut note = notetype.new_note();
            note.guid = guid.to_string();
            for (text, field) in note.fields_mut().iter_mut().zip(&notetype.fields) {
                *text = format!("{guid} {}", field.name);
            }
            col.add_note(&mut note, DeckId(1)).unwrap();
            let id = first_id.unwrap_or(1000 * self.count as i64) + idx as i64;
            for sql in [
                "update notes set id = ? where id = ?",
                "update cards set nid = ? where nid = ?",
            ] {
                col.storage.db.execute(sql, [id, note.id.0]).unwrap();
            }
        }
        let path = self.dir.path().join(format!("{}.apkg", self.count));
        col.export_apkg(
            &path,
            ExportAnkiPackageOptions::default(),
            SearchNode::WholeCollection,
            None,
        )
        .unwrap();
        path
    }
}

/// The fields with content, and the cards of a note.
#[derive(Debug, PartialEq, Eq)]
struct NoteContent {
    fields: BTreeMap<String, String>,
    cards: Vec<CardContent>,
}

#[derive(Debug, PartialEq, Eq)]
struct CardContent {
    id: CardId,
    template: String,
    front: String,
}

impl NoteContent {
    fn templates(&self) -> Vec<&str> {
        self.cards
            .iter()
            .map(|c| c.template.as_str())
            .sorted()
            .collect()
    }

    fn fronts(&self) -> Vec<&str> {
        self.cards
            .iter()
            .map(|c| c.front.as_str())
            .sorted()
            .collect()
    }

    fn assert_untouched(&self, guid: &str, prefix: &str, count: usize) {
        let names: Vec<_> = (1..=count).map(|n| format!("{prefix}{n}")).collect();
        let fields = names
            .iter()
            .map(|name| (name.clone(), format!("{guid} {name}")))
            .collect();
        assert_eq!(self.fields, fields, "fields of {guid}");
        assert_eq!(self.templates(), names, "cards of {guid}");
        let fronts: Vec<_> = names
            .iter()
            .map(|name| format!("{name}: {guid} {name}"))
            .collect();
        assert_eq!(self.fronts(), fronts, "fronts of {guid}");
    }
}

impl Collection {
    /// Returns the number of notes skipped because of a conflicting notetype.
    fn import_with_merge(&mut self, path: &PathBuf, merge_notetypes: bool) -> usize {
        self.import_apkg(
            path,
            ImportAnkiPackageOptions {
                merge_notetypes,
                ..Default::default()
            },
        )
        .unwrap()
        .output
        .conflicting
        .len()
    }

    fn import_with_merge_and_condition(&mut self, path: &PathBuf, update_notes: UpdateCondition) {
        self.import_apkg(
            path,
            ImportAnkiPackageOptions {
                merge_notetypes: true,
                update_notes: update_notes as i32,
                ..Default::default()
            },
        )
        .unwrap();
    }

    fn assert_no_empty_cards(&mut self) {
        for (_, notes) in self.empty_cards().unwrap() {
            assert!(notes.is_empty());
        }
    }

    /// Notes by guid.
    fn note_contents(&mut self) -> BTreeMap<String, NoteContent> {
        self.storage
            .get_all_notes()
            .into_iter()
            .map(|note| {
                let nt = self.get_notetype(note.notetype_id).unwrap().unwrap();
                assert_eq!(note.fields().len(), nt.fields.len());
                let fields = nt
                    .field_names()
                    .cloned()
                    .zip(note.fields().iter().cloned())
                    .filter(|(_, text)| !text.is_empty())
                    .collect();
                let cards = self
                    .storage
                    .all_cards_of_note(note.id)
                    .unwrap()
                    .into_iter()
                    .map(|c| CardContent {
                        id: c.id,
                        template: nt.templates[c.template_idx as usize].name.clone(),
                        front: self
                            .render_existing_card(c.id, false, false)
                            .unwrap()
                            .question()
                            .into(),
                    })
                    .collect();
                (note.guid, NoteContent { fields, cards })
            })
            .collect()
    }
}

/// Two decks may use the same notetype id by accident, or a notetype may have
/// been changed by both the user and the author of the deck.
#[test]
fn reimporting_into_merged_notetype_does_not_add_cards_again() {
    for newer_prefix in ["a", "b"] {
        let mut writer = PackageWriter::new();
        let mut a = numbered_notetype(1, "a", 2);
        let mut b = numbered_notetype(1, "b", 3);
        for nt in [&mut a, &mut b] {
            nt.mtime_secs.0 = 10 + nt.name.starts_with(newer_prefix) as i64;
        }
        let packages = [writer.write(&a, &["a_x"]), writer.write(&b, &["b_x"])];

        let (mut col, _tempdir) = open_fs_test_collection("target");
        for path in &packages {
            col.import_with_merge(path, true);
        }
        let before = col.note_contents();
        before["a_x"].assert_untouched("a_x", "a", 2);
        before["b_x"].assert_untouched("b_x", "b", 3);

        for path in &packages {
            col.import_with_merge(path, true);
        }
        assert_eq!(col.note_contents(), before);
    }
}

#[test]
fn cards_of_notes_imported_with_new_id_keep_their_template() {
    let mut writer = PackageWriter::new();
    let a = numbered_notetype(1, "a", 2);
    let b = numbered_notetype(1, "b", 2);
    let packages = [
        writer.write(&a, &["a_x"]),
        writer.write_with_note_ids(&b, &["b_x", "b_y"], Some(50)),
        // the ids of these notes are taken
        writer.write_with_note_ids(&b, &["b_z", "b_w"], Some(50)),
    ];

    let (mut col, _tempdir) = open_fs_test_collection("target");
    for path in &packages {
        col.import_with_merge(path, true);
    }

    let notes = col.note_contents();
    notes["a_x"].assert_untouched("a_x", "a", 2);
    for guid in ["b_x", "b_y", "b_z", "b_w"] {
        notes[guid].assert_untouched(guid, "b", 2);
    }
}

/// The incoming notetype may already be in use when existing notes are changed
/// to it, e.g. if the package was imported with merging disabled first.
#[test]
fn merging_conflicting_notetypes_keeps_notes_already_using_incoming_one() {
    // notes of a and b share a notetype, and its fields may be in either order
    for first in ["a", "b"] {
        let mut writer = PackageWriter::new();
        let old_a = numbered_notetype(1, "a", 2);
        let b = numbered_notetype(1, "b", 3);
        // a was given its own notetype id in a later version
        let mut new_a = old_a.clone();
        new_a.id.0 = 2;
        new_a.name = "a 2".into();
        let mut old_packages = vec![
            writer.write(&old_a, &["a_old", "a_older"]),
            writer.write(&b, &["b_x"]),
        ];
        if first == "b" {
            old_packages.reverse();
        }
        let new_package = writer.write(&new_a, &["a_old", "a_older", "a_new", "a_newer"]);

        let (mut col, _tempdir) = open_fs_test_collection("target");
        for path in &old_packages {
            col.import_with_merge(path, true);
        }
        assert_eq!(col.import_with_merge(&new_package, false), 2);
        let before = col.note_contents();

        assert_eq!(col.import_with_merge(&new_package, true), 0);
        let after = col.note_contents();
        for guid in ["a_old", "a_older", "a_new", "a_newer"] {
            after[guid].assert_untouched(guid, "a", 2);
        }
        after["b_x"].assert_untouched("b_x", "b", 3);
        // no card was replaced
        assert_eq!(after, before);
        let a_notes = col.search_notes_unordered(NotetypeId(2)).unwrap();
        assert_eq!(a_notes.len(), 4);

        col.undo().unwrap();
        assert_eq!(col.note_contents(), before);
        let a_notes = col.search_notes_unordered(NotetypeId(2)).unwrap();
        assert_eq!(a_notes.len(), 2);
        assert_eq!(
            col.get_notetype(NotetypeId(2))
                .unwrap()
                .unwrap()
                .fields
                .len(),
            2
        );

        // nothing changes when importing again
        for _ in 0..2 {
            col.import_with_merge(&new_package, true);
            assert_eq!(col.note_contents(), before);
        }
    }
}

#[test]
fn merging_multiple_conflicting_notetypes_into_one_keeps_all_notes() {
    let mut writer = PackageWriter::new();
    let incoming = numbered_notetype(1, "a", 2);
    let packages = [("x", 2), ("y", 3), ("z", 4)].map(|(extra, id)| {
        // has the fields and templates of a, and its own ones in front of them
        let mut nt = numbered_notetype(id, extra, 2);
        nt.fields.extend(incoming.fields.iter().cloned());
        nt.templates.extend(incoming.templates.iter().cloned());
        writer.write(&nt, &[extra])
    });
    let new_package = writer.write(&incoming, &["x", "y", "z", "new"]);

    let (mut col, _tempdir) = open_fs_test_collection("target");
    for path in &packages {
        col.import_with_merge(path, false);
    }
    let before = col.note_contents();
    assert_eq!(before["x"].templates(), ["a1", "a2", "x1", "x2"]);

    col.import_with_merge_and_condition(&new_package, UpdateCondition::Never);

    let mut after = col.note_contents();
    after.remove("new").unwrap().assert_untouched("new", "a", 2);
    assert_eq!(after, before);
    let all_notes = col.search_notes_unordered(NotetypeId(1)).unwrap();
    assert_eq!(all_notes.len(), 4);
}

/// A template that only the existing notetype has must use the new name of a
/// field that was renamed in the incoming one.
#[test]
fn merging_conflicting_notetypes_renames_fields_in_existing_templates() {
    let existing = numbered_notetype(1, "a", 2);
    // a changed copy of the notetype keeps the ids of its fields and templates
    let mut incoming = existing.clone();
    incoming.id.0 = 2;
    incoming.name = "copy".into();
    incoming.fields[1].name = "renamed".into();
    incoming.templates.truncate(1);

    for (condition, a2_front) in [
        (UpdateCondition::Never, "a2: x a2"),
        (UpdateCondition::Always, "a2: x renamed"),
    ] {
        let mut writer = PackageWriter::new();
        let old_package = writer.write(&existing, &["x"]);
        let new_package = writer.write(&incoming, &["x", "y"]);
        let (mut col, _tempdir) = open_fs_test_collection("target");
        col.import_with_merge(&old_package, true);
        // ensure the incoming note differs
        col.storage
            .db
            .execute("update notes set mod = 1", [])
            .unwrap();

        col.import_with_merge_and_condition(&new_package, condition);
        let notes = col.note_contents();
        assert_eq!(notes["x"].fronts(), ["a1: x a1", a2_front]);
        assert_eq!(notes["y"].fronts(), ["a1: y a1"]);
        col.assert_no_empty_cards();
    }
}

/// Fields that share a name, but not an id, are separate fields.
#[test]
fn merging_conflicting_notetypes_keeps_fields_with_same_name_apart() {
    let mut writer = PackageWriter::new();
    let old_package = writer.write(&numbered_notetype(1, "a", 2), &["x"]);
    let new_package = writer.write(&numbered_notetype(2, "a", 2), &["x", "y"]);
    let (mut col, _tempdir) = open_fs_test_collection("target");
    col.import_with_merge(&old_package, true);
    let before = col.note_contents();

    col.import_with_merge_and_condition(&new_package, UpdateCondition::Never);
    let after = col.note_contents();
    after["y"].assert_untouched("y", "a", 2);
    // the existing cards still show the existing fields
    for card in &before["x"].cards {
        let card_after = after["x"].cards.iter().find(|c| c.id == card.id).unwrap();
        assert_eq!(card_after.front, card.front);
    }
}
