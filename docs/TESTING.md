# How to run the tests

```bash
# Backend unit + API tests (real EfficientNet-B3 graph, demo head, synthetic images)
cd backend && python -m pytest -q

# Frontend unit/component tests
cd frontend && npm test

# Production build + type check
cd frontend && npm run build

# End-to-end in a real browser (needs both servers running)
cd backend && ROP_MODEL_PATH=/nonexistent.keras uvicorn app.main:app --port 8000 &
cd frontend && npm run dev &
cd frontend && npx playwright install chromium   # once; or PW_CHANNEL=chrome to use installed Chrome
PW_CHANNEL=chromium npm run e2e                     # writes screenshots to docs/screenshots/
```
