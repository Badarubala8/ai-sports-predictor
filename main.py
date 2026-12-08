import os
import time
from datetime import date, timedelta
from typing import Optional
from math import exp, factorial
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="AI Sports Predictor", version="0.3.1")
PREDICTION_CACHE = {}
PREDICTION_CACHE_TTL = 300
app.mount("/static", StaticFiles(directory="static"), name="static")
FOOTBALL_CODES = {"EPL":"PL", "LaLiga":"PD", "Bundesliga":"BL1", "SerieA":"SA", "Ligue1":"FL1", "UCL":"CL"}

@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse("static/index.html")

@app.get("/api/health")
def health():
    return {"status":"ok", "app":"AI Sports Predictor", "version":"0.3.1"}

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
    return {"home_for":0,"home_against":0,"home_n":0,"away_for":0,"away_against":0,"away_n":0,"played":0,"recent":[]}

def add_finished_match(stats, match, h2h):
    home=match.get("homeTeam",{}).get("name")
    away=match.get("awayTeam",{}).get("name")
    score=match.get("score",{}).get("fullTime",{})
    hg,ag=score.get("home"),score.get("away")
    if not home or not away or hg is None or ag is None: return
    hs=stats.setdefault(home,team_stats_template())
    aws=stats.setdefault(away,team_stats_template())
    hs["home_for"]+=hg; hs["home_against"]+=ag; hs["home_n"]+=1; hs["played"]+=1
    aws["away_for"]+=ag; aws["away_against"]+=hg; aws["away_n"]+=1; aws["played"]+=1
    hs["recent"].append({"gf":hg,"ga":ag,"result":"W" if hg>ag else ("D" if hg==ag else "L")})
    aws["recent"].append({"gf":ag,"ga":hg,"result":"W" if ag>hg else ("D" if ag==hg else "L")})
    hs["recent"]=hs["recent"][-5:]; aws["recent"]=aws["recent"][-5:]
    key=tuple(sorted((home,away)))
    item=h2h.setdefault(key,{"matches":0,"goals_for":{home:0,away:0}})
    item["matches"]+=1
    item["goals_for"].setdefault(home,0); item["goals_for"].setdefault(away,0)
    item["goals_for"][home]+=hg; item["goals_for"][away]+=ag

def recent_rate(team, field, fallback):
    rows=team.get("recent",[])[-5:]
    return sum(row[field] for row in rows)/len(rows) if rows else fallback

def expected_goals(stats, home, away, league_home, league_away, h2h):
    h=stats.get(home,team_stats_template())
    a=stats.get(away,team_stats_template())
    prior=4.0
    h_scored=(h["home_for"]+prior*league_home)/(h["home_n"]+prior)
    h_conceded=(h["home_against"]+prior*league_away)/(h["home_n"]+prior)
    a_scored=(a["away_for"]+prior*league_away)/(a["away_n"]+prior)
    a_conceded=(a["away_against"]+prior*league_home)/(a["away_n"]+prior)
    season_h=league_home*(h_scored/max(league_home,0.1))*(a_conceded/max(league_home,0.1))
    season_a=league_away*(a_scored/max(league_away,0.1))*(h_conceded/max(league_away,0.1))
    recent_h=(recent_rate(h,"gf",league_home)+recent_rate(a,"ga",league_home))/2
    recent_a=(recent_rate(a,"gf",league_away)+recent_rate(h,"ga",league_away))/2
    xgh=0.75*season_h+0.25*recent_h
    xga=0.75*season_a+0.25*recent_a
    meeting=h2h.get(tuple(sorted((home,away))))
    if meeting and meeting["matches"]>=2:
        count=meeting["matches"]
        h2h_h=meeting["goals_for"].get(home,0)/count
        h2h_a=meeting["goals_for"].get(away,0)/count
        xgh=0.92*xgh+0.08*h2h_h
        xga=0.92*xga+0.08*h2h_a
    return max(0.15,min(4.0,xgh)),max(0.15,min(4.0,xga))

def outcome_probabilities(xgh,xga):
    probs={"home":0.0,"draw":0.0,"away":0.0}
    for hg in range(11):
        ph=poisson_probability(hg,xgh)
        for ag in range(11):
            value=ph*poisson_probability(ag,xga)
            if hg>ag: probs["home"]+=value
            elif hg==ag: probs["draw"]+=value
            else: probs["away"]+=value
    total=sum(probs.values())
    return {key:value/total for key,value in probs.items()}

def backtest_matches(matches):
    stats={}; h2h={}
    goals_home=goals_away=played=0
    brier_model=brier_base=0.0
    correct=base_correct=0
    tested=0
    outcome_counts={"home":1,"draw":1,"away":1}
    for match in matches:
        if match.get("status")!="FINISHED": continue
        home=match.get("homeTeam",{}).get("name")
        away=match.get("awayTeam",{}).get("name")
        score=match.get("score",{}).get("fullTime",{})
        hg,ag=score.get("home"),score.get("away")
        if not home or not away or hg is None or ag is None: continue
        hs=stats.get(home,team_stats_template())
        aws=stats.get(away,team_stats_template())
        if hs["played"]>=3 and aws["played"]>=3 and played>=10:
            league_home=goals_home/played
            league_away=goals_away/played
            xgh,xga=expected_goals(stats,home,away,league_home,league_away,h2h)
            probs=outcome_probabilities(xgh,xga)
            actual="home" if hg>ag else ("away" if hg<ag else "draw")
            baseline_total=sum(outcome_counts.values())
            baseline={key:value/baseline_total for key,value in outcome_counts.items()}
            correct+=int(max(probs,key=probs.get)==actual)
            base_correct+=int(max(baseline,key=baseline.get)==actual)
            for key in ("home","draw","away"):
                target=1.0 if key==actual else 0.0
                brier_model+=(probs[key]-target)**2
                brier_base+=(baseline[key]-target)**2
            tested+=1
        add_finished_match(stats,match,h2h)
        outcome="home" if hg>ag else ("away" if hg<ag else "draw")
        outcome_counts[outcome]+=1
        goals_home+=hg; goals_away+=ag; played+=1
    return stats,h2h,goals_home,goals_away,played,{
        "tested_matches":tested,
        "accuracy":round(correct/tested,4) if tested else None,
        "baseline_accuracy":round(base_correct/tested,4) if tested else None,
        "brier_score":round(brier_model/(tested*3),4) if tested else None,
        "baseline_brier_score":round(brier_base/(tested*3),4) if tested else None,
        "method":"chronological walk-forward; expanding outcome-rate baseline; only earlier matches used for each test"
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
    stats, h2h, gh, ga, n, backtest = backtest_matches(all_matches)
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
            xgh, xga = expected_goals(stats, home, away, league_home, league_away, h2h)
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
        "model":"Personal Football Predictor v2", "validation":"passed" if validated else "experimental",
        "backtest":backtest, "predictions":predictions,
        "message":"Experimental estimates, not guarantees. Uses venue-specific scoring, recent five-match form and limited head-to-head history. Validation requires at least 30 walk-forward matches and a better Brier score than the expanding historical-rate baseline."
    }
    PREDICTION_CACHE[league] = {"time":time.monotonic(), "data":result}
    return result


ODDS_BENCHMARK_CACHE = {}

@app.get("/api/benchmark/sportybet")
async def sportybet_benchmark(league: str = "EPL"):
    if league not in FOOTBALL_CODES:
        raise HTTPException(400, "Unsupported competition")
    cached = ODDS_BENCHMARK_CACHE.get(league)
    if cached and time.monotonic() - cached["time"] < 180:
        return cached["data"]
    key = os.getenv("ODDSRELAY_KEY")
    if not key:
        return {"configured":False,"provider":"OddsRelay","bookmaker":"SportyBet Nigeria",
                "message":"Add ODDSRELAY_KEY in Render Environment to compare model probabilities with SportyBet market odds."}
    model = await football_predictions(league)
    params = {"region":"ng","sports":"soccer","bookmakers":"sportybet_ng","markets":"h2h","limit":100,"inPlay":"exclude"}
    async with httpx.AsyncClient(timeout=25) as client:
        response = await client.get("https://api.oddsrelay.io/v2/odds/raw",
            headers={"Authorization":f"Bearer {key}","Accept-Encoding":"gzip"}, params=params)
    if response.status_code == 429:
        raise HTTPException(429, "Odds provider rate limit reached. Please wait before retrying.")
    if response.status_code == 402:
        raise HTTPException(402, "Odds provider token balance is insufficient. Check your OddsRelay usage before retrying.")
    if response.status_code >= 400:
        raise HTTPException(502, "Could not retrieve SportyBet odds from the odds provider.")
    payload = response.json()
    events = payload.get("data",[]) if isinstance(payload,dict) else []
    model_rows = model.get("predictions",[])
    output = []
    for event in events:
        home, away = event.get("home_team"), event.get("away_team")
        if not home or not away:
            continue
        bookmaker = next((b for b in event.get("bookmakers",[]) if b.get("key")=="sportybet_ng"),None)
        if not bookmaker:
            continue
        market = next((m for m in bookmaker.get("markets",[]) if m.get("key")=="h2h"),None)
        if not market:
            continue
        raw = {}
        for outcome in market.get("outcomes",[]):
            name = str(outcome.get("name","")).strip().casefold()
            price = outcome.get("price")
            if not isinstance(price,(int,float)) or price <= 1:
                continue
            if name == str(home).strip().casefold(): raw["home"] = 1/price
            elif name == str(away).strip().casefold(): raw["away"] = 1/price
            elif name in ("draw","tie"): raw["draw"] = 1/price
        if len(raw) != 3:
            continue
        margin = sum(raw.values())
        market_probs = {k:round(v/margin*100,1) for k,v in raw.items()}
        match = next((p for p in model_rows
            if str(p.get("home_team","")).casefold()==str(home).casefold()
            and str(p.get("away_team","")).casefold()==str(away).casefold()),None)
        output.append({
            "home_team":home,"away_team":away,"commence_time":event.get("commence_time"),
            "sportybet_odds":{o.get("name"):o.get("price") for o in market.get("outcomes",[]) if isinstance(o.get("price"),(int,float))},
            "market_probabilities":market_probs,
            "model_probabilities":({"home":match.get("home_win"),"draw":match.get("draw"),"away":match.get("away_win")} if match else None),
            "model_match":bool(match)
        })
    result = {"configured":True,"provider":"OddsRelay","bookmaker":"SportyBet Nigeria",
        "region":"ng","events":output,"count":len(output),
        "processed_at":payload.get("meta",{}).get("processed_at") if isinstance(payload,dict) else None,
        "message":"Bookmaker implied probabilities are normalized to remove the overround. This is a market comparison, not proof of predictive accuracy or a betting recommendation."}
    ODDS_BENCHMARK_CACHE[league] = {"time":time.monotonic(),"data":result}
    return result

@app.get("/api/model/status")
def model_status():
    return {"model":"Form + venue + head-to-head Poisson v2", "ready":True, "type":"experimental statistical model", "features":["home/away scoring and conceding","last five match form","head-to-head when at least two meetings exist"], "note":"Chronological walk-forward backtest uses only earlier matches."}
