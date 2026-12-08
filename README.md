# AI Sports Predictor

Responsive football + NBA dashboard built with FastAPI.

## Included
- Football competitions: EPL, La Liga, Bundesliga, Serie A, Ligue 1, UEFA Champions League.
- Football-data.org API integration using the X-Auth-Token header.
- BALLDONTLIE NBA games integration using the Authorization header.
- Provider status endpoint that never reveals secret values.
- Render Blueprint for deployment.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload
```

Set FOOTBALL_DATA_TOKEN and BALLDONTLIE_API_KEY as private environment variables. Never commit real keys.

## API routes
- GET /api/health
- GET /api/providers/status
- GET /api/football?league=EPL
- GET /api/basketball?game_date=YYYY-MM-DD
- GET /api/model/status
- GET /api/predict?sport=football&home_team=Arsenal&away_team=Chelsea

Predictions are deliberately disabled until verified historical data is loaded and chronological backtesting is completed. Free data plans have limits and may delay some information.
