-- dbt_schemes.scheme_pdf_chunks definition

-- Drop table

-- DROP TABLE dbt_schemes.scheme_pdf_chunks;

CREATE TABLE dbt_schemes.scheme_pdf_chunks (
	id bigserial NOT NULL,
	chunk_text text NOT NULL,
	embedding public.vector NULL,
	CONSTRAINT scheme_chunks_pkey PRIMARY KEY (id)
);
