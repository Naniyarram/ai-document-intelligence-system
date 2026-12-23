# Option A · single-container demo

This folder captures the files used for the sample-only build based on commit
`e4a37b161d7dadc67bc1d3a5730f8ada270047b2`. Keep the overlay separate from
the full application. The root CI deployment job targets a different architecture.

| Local build evidence | SHA-256 |
| --- | --- |
| Base image index with offline models | `91d309cb8e018d1376d53df4c3d397b5c07af6165986ef3bd60d578a8bdf3d14` |
| Option A source fingerprint | `c5822f9516f0f9587f5cfbc62e77b034b923643a9c76d7713aa8c17240c03cec` |
| Tested image index | `ca4b99bdec1e79506de4c7360677c1c49941ad51779437fb53683a6a62979d84` |
| Tested Linux amd64 manifest | `d213fe183cfa8bb561ba5bdb8b11ef83006068328fa3f4d8fcb969b5740cae85` |
| Tested image configuration | `4cde175676ffc9f2d4a0fa2f7cb36436f90dbf986b903cf2d3cac6005db59a3f` |

The Dockerfile requires the previously verified local base with both model caches.
Its registry-shaped tag is local and does not establish registry availability.
The source check verifies file identity only. It cannot attest the base image,
the resulting container, Git provenance or the registry digest.

To verify the files, run `python -m pytest tests/test_option_a_source.py` from the
repository root. For an approved rebuild using the verified local base, use this
directory as the Docker context, set BASE to the verified base reference and
DEMO_SHA to the complete source fingerprint. Use a fresh local tag, verify the
resulting image and test the actual artifact before promoting it.

The app opens one bundled text agreement. It uses local embeddings, embedded
Chroma, local excerpts and session-only reviews. There is no document upload,
external inference, worker or public API. Keep the demo isolated from uploaded
documents and provider secrets. The sample index can be rebuilt on replacement.
The public demo does not support durable user data.

The recorded local scan had four critical and 94 high package findings. Before
public release, review security exposure and record the decision for this image.
