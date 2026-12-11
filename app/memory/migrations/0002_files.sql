CREATE TABLE memory_files (
  id           uuid PRIMARY KEY,
  user_id      bigint NOT NULL,
  filename     text   NOT NULL,
  mime         text   NOT NULL,
  size_bytes   bigint NOT NULL,
  sha256       text   NOT NULL,
  s3_key       text   NOT NULL,
  kind         text   NOT NULL CHECK (kind IN ('pdf','text','transcript')),
  status       text   NOT NULL DEFAULT 'queued'
               CHECK (status IN ('queued','processing','ready','failed')),
  error_code   text,
  chunks_count int    NOT NULL DEFAULT 0,
  created_at   timestamptz NOT NULL DEFAULT now(),
  ready_at     timestamptz
);
CREATE UNIQUE INDEX memory_files_user_sha ON memory_files (user_id, sha256);
CREATE INDEX memory_files_user ON memory_files (user_id, created_at DESC);

CREATE TABLE memory_chunks (
  id              uuid PRIMARY KEY,
  file_id         uuid NOT NULL REFERENCES memory_files(id) ON DELETE CASCADE,
  user_id         bigint NOT NULL,
  ord             int  NOT NULL,
  page            int,
  content         text NOT NULL,
  embedding       vector(1024) NOT NULL,
  embedding_model text NOT NULL,
  tsv             tsvector GENERATED ALWAYS AS (to_tsvector('russian', content)) STORED
);
CREATE INDEX memory_chunks_hnsw ON memory_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX memory_chunks_tsv  ON memory_chunks USING gin (tsv);
CREATE INDEX memory_chunks_file ON memory_chunks (file_id, ord);
