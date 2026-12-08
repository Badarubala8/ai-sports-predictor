# AI Sports Predictor

Responsive football + NBA dashboard built with FastAPI.

## Features
- Football competitions: Premier League, La Liga, Bundesliga, Serie A, Ligue 1 and UEFA Champions League.
- Football-data.org integration using the X-Auth-Token header.
- BALLDONTLIE NBA games integration.
- Secret-safe provider status endpoint.
- Render deployment blueprint.

## Run locally

```bash
python -m venv .venv
pip install -r requirements.txt
uvicorn main:app --reload
```

Set FOOTBALL_DATA_TOKEN and BALLDONTLIE_API_KEY as environment variables. Never commit real API keys or .env files.

## API endpoints
- GET /api/health
- GET /api/providers/status
- GET /api/football?league=EPL
- GET /api/basketball?game_date=YYYY-MM-DD
- GET /api/model/status
- GET /api/predict?sport=football&home_team=Arsenal&away_team=Chelsea

## Prediction integrity
Predictions are intentionally disabled until verified historical data is collected and chronological backtesting is completed. The app does not fabricate probabilities or scores. Free provider tiers may have rate limits and delayed or limited data.