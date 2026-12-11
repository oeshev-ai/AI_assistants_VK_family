ALTER TABLE memory_files ADD COLUMN processing_at timestamptz;
ALTER TABLE memory_files ADD COLUMN facts_processing_at timestamptz;
