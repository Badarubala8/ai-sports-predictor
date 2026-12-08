async function load(url,target){const el=document.getElementById(target);el.textContent="Loading…";try{const r=await fetch(url);const d=await r.json();el.textContent=JSON.stringify(d,null,2)}catch(e){el.textContent="Unable to load data. Check the server and provider configuration."}}
document.getElementById("loadFootball").onclick=()=>load("/api/football?league="+encodeURIComponent(document.getElementById("league").value),"footballOut");
document.getElementById("loadNBA").onclick=()=>{const d=document.getElementById("gameDate").value;load("/api/basketball"+(d?"?game_date="+d:""),"nbaOut")};
fetch("/api/health").then(r=>r.json()).then(d=>document.getElementById("health").textContent="API status: "+d.status).catch(()=>document.getElementById("health").textContent="API unavailable");
