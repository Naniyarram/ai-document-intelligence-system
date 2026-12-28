# Temporary document uploads

Build from the repository root with `docker build --platform linux/amd64 -f deploy/uploads/Dockerfile -t docai-uploads:local .` after logging in to the existing registry. The default base is the verified sample-only digest with cached CPU models. CI substitutes a fresh build of the repository with both models downloaded. Repeat the offline check on the exact release image.

```bash
docker run --rm --network none --cpus=1 --memory=2g --memory-swap=2g docai-uploads:local python -u -m scripts.check_upload_image
docker run --rm --cpus=1 --memory=2g --memory-swap=2g -p 127.0.0.1:8501:8501 docai-uploads:local
```

Streamlit uses the original styling, question view, sample agreement, schema extraction and review forms. The public entry point keeps external providers and remote databases disabled. Each visitor has an independent workspace and random collection IDs. Only the models and embedded Chroma client are shared. The upload view never lists database collections. Keep one replica per revision.

The default limits are three files per session, 5 MiB per upload, 15 PDF pages or TIFF frames, 60,000 extracted characters, 128 chunks per file and 24 live collections per replica. Configure MAX_DOCUMENTS, MAX_UPLOAD_MB, PARSE_SECONDS and SESSION_TTL_SECONDS. Match Streamlit's server upload and message limits to the application limit. The parser has a 75 second wall clock deadline and a 640 MiB address space limit. These limits apply to parsing, not model inference. Model work is serialized, with smaller encoding batches. A busy visitor may need to retry.

Use non-sensitive documents. Avoid private customer records. Files are read from a temporary directory which is removed at the end of parsing. Streamlit manages transport buffers. Clear session removes the session's collections and state. A sweep every 30 seconds removes the in-memory indexes and clears the application's result, record and review maps after 15 idle minutes. A disconnected browser or a previously rendered page can retain its own copy. No durable archive or guaranteed memory erasure is provided.

Use digital or scanned PDF, DOCX, UTF-8 TXT and CSV, XLSX, PPTX, PNG, JPEG or TIFF. English Tesseract reads image text. Embedded Office images are separate logical sections. Visual reasoning, macros, legacy binary Office formats, encrypted files and arbitrary chart interpretation are out of scope. Spreadsheet extraction uses saved cell values. Check OCR, dates and totals against the original before relying on them. Page references for text, spreadsheets and slide decks refer to logical sections, rows or slides.

The parser runs as a separate non-root process with a small environment. It shares the container kernel, filesystem permissions and network. Resource limits reduce risk and do not replace security updates or a dedicated sandbox. Re-scan the release digest and review parser advisories before public staging. Staging revision URLs are publicly accessible even at zero share of the main domain.
