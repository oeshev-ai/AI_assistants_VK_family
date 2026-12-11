CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE memory_facts (
  id            uuid PRIMARY KEY,
  user_id       bigint NOT NULL,
  fact          text   NOT NULL CHECK (char_length(fact) BETWEEN 1 AND 300),
  embedding     vector(1024) NOT NULL,
  embedding_model text NOT NULL,
  source_kind   text   NOT NULL CHECK (source_kind IN ('explicit','dialogue')),
  source_ref    text,
  confidence    real   NOT NULL DEFAULT 1.0,
  status        text   NOT NULL DEFAULT 'active' CHECK (status IN ('active','superseded')),
  superseded_by uuid REFERENCES memory_facts(id),
  created_at    timestamptz NOT NULL DEFAULT now(),
  last_used_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX memory_facts_user_active ON memory_facts (user_id, created_at DESC) WHERE status = 'active';
CREATE INDEX memory_facts_hnsw ON memory_facts USING hnsw (embedding vector_cosine_ops);
