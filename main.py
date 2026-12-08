import os
from datetime import date
from typing import Optional
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="AI Sports Predictor", version="0.2.0")
app.mount("/static", StaticFiles(directory="static"), name="static")
FOOTBALL_CODES = {"EPL":"PL", "LaLiga":"PD", "Bundesliga":"BL1", "SerieA":"SA", "Ligue1":"FL1", "UCL":"CL"}

@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse("static/index.html")

@app.get("/api/health")
def health():
    return {"status":"ok", "app":"AI Sports Predictor", "version":"0.2.0"}

@app.get("/api/providers/status")
def providers():
    return {"football_data_configured":bool(os.getenv("FOOTBALL_DATA_TOKEN")), "balldontlie_configured":bool(os.getenv("BALLDONTLIE_API_KEY")), "note":"Secret values are never returned by this endpoint."}

@app.get("/api/football")
async def football(league: str = "EPL", date_from: Optional[date] = None, date_to: Optional[date] = None):
    if league not in FOOTBALL_CODES:
        raise HTTPException(400, "Unsupported competition")
    token = os.getenv("FOOTBALL_DATA_TOKEN")
    if not token:
        return {"provider":"football-data.org", "configured":False, "competition":league, "matches":[], "message":"Add FOOTBALL_DATA_TOKEN in the hosting environment."}

    # Default to the next 14 days so the dashboard does not fill with old results.
    start = date_from or date.today()
    end = date_to or (start + __import__("datetime").timedelta(days=14))
    if end < start:
        raise HTTPException(400, "date_to must be on or after date_from")

    url = f"https://api.football-data.org/v4/competitions/{FOOTBALL_CODES[league]}/matches"
    params = {"dateFrom": start.isoformat(), "dateTo": end.isoformat()}
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(url, headers={"X-Auth-Token":token}, params=params)
    if response.status_code >= 400:
        raise HTTPException(response.status_code, "Football data provider request failed")
    matches = response.json().get("matches", [])
    upcoming_statuses = {"SCHEDULED", "TIMED", "IN_PLAY", "PAUSED"}
    matches = [m for m in matches if m.get("status") in upcoming_statuses]
    matches.sort(key=lambda m: m.get("utcDate", ""))
    return {"provider":"football-data.org", "configured":True, "competition":league,
            "date_from":start.isoformat(), "date_to":end.isoformat(),
            "matches":matches, "count":len(matches),
            "message":"Upcoming fixtures only; predictions are a separate feature."}

@app.get("/api/basketball")
async def basketball(game_date: Optional[date] = None):
    key = os.getenv("BALLDONTLIE_API_KEY")
    if not key:
        return {"provider":"balldontlie", "configured":False, "games":[], "message":"Add BALLDONTLIE_API_KEY in the hosting environment."}
    params = {}
    if game_date:
        params["dates[]"] = game_date.isoformat()
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get("https://api.balldontlie.io/v1/games", headers={"Authorization":key}, params=params)
    if response.status_code >= 400:
        raise HTTPException(response.status_code, "NBA data provider request failed")
    return {"provider":"balldontlie", "configured":True, "games":response.json().get("data",[])}

@app.get("/api/model/status")
def model_status():
    return {"model":"baseline-elo-placeholder", "ready":False, "reason":"Prediction model requires a verified historical dataset and backtesting before publishing probabilities."}

@app.get("/api/predict")
def predict(sport: str, home_team: str, away_team: str, competition: str = "EPL"):
    return {"available":False, "sport":sport, "competition":competition, "home_team":home_team, "away_team":away_team, "message":"Predictions are disabled until sufficient verified historical data is loaded and the model passes chronological backtesting."}
