ALTER TABLE memory_files DROP CONSTRAINT memory_files_kind_check;
ALTER TABLE memory_files ADD CONSTRAINT memory_files_kind_check
  CHECK (kind IN ('pdf','text','transcript','vision','scan'));

CREATE INDEX memory_facts_decay ON memory_facts (last_used_at)
  WHERE status = 'active' AND source_kind = 'dialogue';
CREATE INDEX memory_facts_superseded ON memory_facts (created_at)
  WHERE status = 'superseded';
CREATE INDEX memory_files_failed ON memory_files (created_at)
  WHERE status = 'failed';
