CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
    id text PRIMARY KEY, filename text NOT NULL, pdf bytea NOT NULL,
    ready boolean NOT NULL DEFAULT false
);
CREATE TABLE IF NOT EXISTS blocks (
    doc text REFERENCES documents ON DELETE CASCADE, id text, page integer NOT NULL,
    kind text NOT NULL CHECK (kind IN ('text','table','image')),
    bbox real[] NOT NULL, body text NOT NULL, preview bytea,
    lexical vector(1024) NOT NULL, description text, visual vector(512),
    PRIMARY KEY(doc,id)
);
CREATE TABLE IF NOT EXISTS passages (
    doc text, block text, seq int, body text NOT NULL, embedding vector(384) NOT NULL,
    PRIMARY KEY(doc,block,seq),
    FOREIGN KEY(doc,block) REFERENCES blocks(doc,id) ON DELETE CASCADE
);
