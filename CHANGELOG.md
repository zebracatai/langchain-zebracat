# Changelog

## 0.2.0 (2026-12-30)

### Added
- `auth="account"` on every tool and on `ZebracatToolkit`: use the Zebracat account you signed in with
  (`python -m zebracat login`). It pays from your plan's credit.
- `access_token` on every tool and on `ZebracatToolkit`: your app's own OAuth token, as a string or as a function that
  is called before each request.

### Changed
- Needs `zebracat` 0.4 or newer. An API key works as before.
- Keys and tokens stay out of a tool's or toolkit's `repr`, its `model_dump()` and its validation errors.

## 0.1.0 (2026-12-22)

- First release: plan a video, answer its question, generate it and read it.
