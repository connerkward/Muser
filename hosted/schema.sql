-- The hosted replica (CEN-76/78): everything here except what `origin = 'hosted'` says can be thrown away and pushed again from the Mac.
CREATE TABLE IF NOT EXISTS images (
  n INTEGER PRIMARY KEY, image_id TEXT UNIQUE NOT NULL, digest TEXT NOT NULL, folder TEXT, day TEXT, caption TEXT, whys TEXT NOT NULL DEFAULT '[]',
  cluster TEXT, related TEXT NOT NULL DEFAULT '[]', junk REAL, nsfw REAL, aesthetic REAL, width INTEGER, height INTEGER, drive_file_id TEXT, source_url TEXT, platform TEXT
);
-- rowid = images.n: looking a row up by an unindexed image_id would read the whole table for every image pushed
CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(text, tokenize = 'porter unicode61');
CREATE TABLE IF NOT EXISTS thumbs (image_id TEXT PRIMARY KEY, webp BLOB NOT NULL);
-- seq is the producer's cursor: it asks for what was written here after the last one it has
CREATE TABLE IF NOT EXISTS events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL, image_id TEXT NOT NULL, kind TEXT NOT NULL, context_id TEXT NOT NULL,
  at TEXT NOT NULL, actor TEXT, note TEXT, origin TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_context ON events (context_id, seq);
CREATE INDEX IF NOT EXISTS events_image ON events (image_id);
CREATE TABLE IF NOT EXISTS boards (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, board_id TEXT UNIQUE NOT NULL, context_id TEXT NOT NULL, created_at TEXT NOT NULL, body TEXT NOT NULL, origin TEXT NOT NULL
);
-- phrases asked here: without a vector until the Mac's next sync makes one (CEN-72), from then on searched by meaning
CREATE TABLE IF NOT EXISTS phrases (phrase TEXT PRIMARY KEY, asked_at TEXT NOT NULL, vector BLOB);
CREATE INDEX IF NOT EXISTS phrases_open ON phrases (asked_at) WHERE vector IS NULL;
-- images and whys given here, waiting for the Mac (CEN-75). An image leaves this table as soon as the Mac says it has it (meta 'took' = up to which seq)
CREATE TABLE IF NOT EXISTS captures (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, image_id TEXT NOT NULL, why TEXT, provenance TEXT NOT NULL, at TEXT NOT NULL, actor TEXT, image BLOB
);
CREATE INDEX IF NOT EXISTS captures_image ON captures (image_id);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
