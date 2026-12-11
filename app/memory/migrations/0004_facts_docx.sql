ALTER TABLE memory_files DROP CONSTRAINT memory_files_kind_check;
ALTER TABLE memory_files ADD CONSTRAINT memory_files_kind_check
  CHECK (kind IN ('pdf','text','transcript','vision','scan','docx'));
ALTER TABLE memory_files ADD COLUMN facts_status text NOT NULL DEFAULT 'none'
  CHECK (facts_status IN ('none','queued','processing','done','failed'));
ALTER TABLE memory_files ADD COLUMN facts_count integer NOT NULL DEFAULT 0;
ALTER TABLE memory_facts DROP CONSTRAINT memory_facts_source_kind_check;
ALTER TABLE memory_facts ADD CONSTRAINT memory_facts_source_kind_check
  CHECK (source_kind IN ('explicit','dialogue','file'));
CREATE INDEX memory_files_facts ON memory_files (user_id, facts_status);
