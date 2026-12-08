import os
import time
from datetime import date, timedelta
from typing import Optional
from math import exp, factorial
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="AI Sports Predictor", version="0.2.1")
PREDICTION_CACHE = {}
PREDICTION_CACHE_TTL = 300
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
    end = date_to or (start + timedelta(days=14))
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


def poisson_probability(goals: int, expected: float) -> float:
    return exp(-expected) * (expected ** goals) / factorial(goals)

def team_stats_template():
    return {"home_for":0, "home_against":0, "home_n":0, "away_for":0, "away_against":0, "away_n":0, "played":0}

def add_finished_match(stats, match):
    home = match.get("homeTeam", {}).get("name")
    away = match.get("awayTeam", {}).get("name")
    score = match.get("score", {}).get("fullTime", {})
    hg, ag = score.get("home"), score.get("away")
    if not home or not away or hg is None or ag is None:
        return
    hs = stats.setdefault(home, team_stats_template())
    aws = stats.setdefault(away, team_stats_template())
    hs["home_for"] += hg; hs["home_against"] += ag; hs["home_n"] += 1; hs["played"] += 1
    aws["away_for"] += ag; aws["away_against"] += hg; aws["away_n"] += 1; aws["played"] += 1

def expected_goals(stats, home, away, league_home, league_away):
    h = stats.get(home, team_stats_template())
    a = stats.get(away, team_stats_template())
    # Small league-average prior prevents extreme rates from tiny samples.
    prior = 2.0
    h_scored = (h["home_for"] + prior * league_home) / (h["home_n"] + prior)
    h_conceded = (h["home_against"] + prior * league_away) / (h["home_n"] + prior)
    a_scored = (a["away_for"] + prior * league_away) / (a["away_n"] + prior)
    a_conceded = (a["away_against"] + prior * league_home) / (a["away_n"] + prior)
    xg_home = league_home * (h_scored / max(league_home, 0.1)) * (a_conceded / max(league_home, 0.1))
    xg_away = league_away * (a_scored / max(league_away, 0.1)) * (h_conceded / max(league_away, 0.1))
    return max(0.15, min(4.0, xg_home)), max(0.15, min(4.0, xg_away))

def outcome_probabilities(xgh, xga):
    home_p = draw_p = away_p = 0.0
    for hg in range(9):
        ph = poisson_probability(hg, xgh)
        for ag in range(9):
            p = ph * poisson_probability(ag, xga)
            if hg > ag: home_p += p
            elif hg == ag: draw_p += p
            else: away_p += p
    total = home_p + draw_p + away_p
    return {"home":home_p/total, "draw":draw_p/total, "away":away_p/total}

def backtest_matches(matches):
    stats = {}
    goals_home = goals_away = game_count = 0
    rows = []
    brier_model = brier_base = 0.0
    correct = 0
    for match in matches:
        if match.get("status") != "FINISHED":
            continue
        home = match.get("homeTeam", {}).get("name")
        away = match.get("awayTeam", {}).get("name")
        score = match.get("score", {}).get("fullTime", {})
        hg, ag = score.get("home"), score.get("away")
        if not home or not away or hg is None or ag is None:
            continue
        hs = stats.get(home, team_stats_template())
        aws = stats.get(away, team_stats_template())
        if hs["played"] >= 3 and aws["played"] >= 3 and game_count >= 10:
            league_home = goals_home / game_count
            league_away = goals_away / game_count
            xgh, xga = expected_goals(stats, home, away, league_home, league_away)
            probs = outcome_probabilities(xgh, xga)
            actual = "home" if hg > ag else ("away" if hg < ag else "draw")
            predicted = max(probs, key=probs.get)
            correct += int(predicted == actual)
            for k in ("home", "draw", "away"):
                target = 1.0 if k == actual else 0.0
                brier_model += (probs[k] - target) ** 2
            base = {"home":0.45, "draw":0.25, "away":0.30}
            for k in base:
                target = 1.0 if k == actual else 0.0
                brier_base += (base[k] - target) ** 2
            rows.append({"actual":actual, "predicted":predicted})
        add_finished_match(stats, match)
        goals_home += hg; goals_away += ag; game_count += 1
    n = len(rows)
    return stats, goals_home, goals_away, game_count, {
        "tested_matches":n,
        "accuracy":round(correct/n, 4) if n else None,
        "brier_score":round(brier_model/(n*3), 4) if n else None,
        "baseline_brier_score":round(brier_base/(n*3), 4) if n else None,
        "method":"chronological walk-forward: each test match uses only earlier finished matches"
    }

@app.get("/api/predictions/football")
async def football_predictions(league: str = "EPL"):
    cached = PREDICTION_CACHE.get(league)
    if cached and time.monotonic() - cached["time"] < PREDICTION_CACHE_TTL:
        return cached["data"]
    if league not in FOOTBALL_CODES:
        raise HTTPException(400, "Unsupported competition")
    token = os.getenv("FOOTBALL_DATA_TOKEN")
    if not token:
        return {"available":False, "message":"Football provider is not configured."}
    url = f"https://api.football-data.org/v4/competitions/{FOOTBALL_CODES[league]}/matches"
    async with httpx.AsyncClient(timeout=25) as client:
        response = await client.get(url, headers={"X-Auth-Token":token})
    if response.status_code == 429:
        raise HTTPException(429, "Football data provider rate limit reached. Please wait 60 seconds before trying again.")
    if response.status_code >= 400:
        raise HTTPException(response.status_code, "Could not retrieve historical fixtures for model")
    all_matches = response.json().get("matches", [])
    all_matches.sort(key=lambda m:m.get("utcDate", ""))
    stats, gh, ga, n, backtest = backtest_matches(all_matches)
    upcoming = [m for m in all_matches if m.get("status") in {"SCHEDULED","TIMED"}]
    predictions = []
    if n >= 10 and n:
        league_home = gh / n if n else 1.4
        league_away = ga / n if n else 1.1
        for match in upcoming:
            home = match.get("homeTeam", {}).get("name")
            away = match.get("awayTeam", {}).get("name")
            if not home or not away:
                continue
            hs = stats.get(home, team_stats_template())
            aws = stats.get(away, team_stats_template())
            if hs["played"] < 3 or aws["played"] < 3:
                continue
            xgh, xga = expected_goals(stats, home, away, league_home, league_away)
            p = outcome_probabilities(xgh, xga)
            predictions.append({
                "date":match.get("utcDate"), "home_team":home, "away_team":away,
                "home_xg":round(xgh,2), "away_xg":round(xga,2),
                "home_win":round(p["home"]*100,1), "draw":round(p["draw"]*100,1),
                "away_win":round(p["away"]*100,1),
                "pick":max(p, key=p.get).replace("home","Home win").replace("draw","Draw").replace("away","Away win")
            })
    validated = bool(backtest["tested_matches"] >= 30 and backtest["brier_score"] is not None and backtest["brier_score"] < backtest["baseline_brier_score"])
    result = {
        "available":len(predictions)>0, "provider":"football-data.org", "competition":league,
        "model":"Poisson goals baseline v1", "validation":"passed" if validated else "experimental",
        "backtest":backtest, "predictions":predictions,
        "message":"Experimental statistical estimates, not guarantees. Validation requires at least 30 walk-forward test matches and a better Brier score than the fixed baseline."
    }
    PREDICTION_CACHE[league] = {"time":time.monotonic(), "data":result}
    return result

@app.get("/api/model/status")
def model_status():
    return {"model":"Poisson goals baseline v1", "ready":True, "type":"experimental statistical model", "note":"Walk-forward backtest is calculated per competition before predictions are returned."}
