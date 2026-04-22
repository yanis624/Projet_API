"""
Air Quality Dashboard
=====================

Tableau de bord interactif pour le diagnostic de la qualité de l'air,
des conditions météorologiques et des pollens pour les communes françaises.

Sources de données :
    - API Découpage Administratif (geo.api.gouv.fr)
    - Open-Meteo Forecast API
    - Open-Meteo Air Quality API
    - World Air Quality Index (WAQI)

Author : Senior Dev Refactor
Python : 3.9+
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import webbrowser

import folium
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ---------------------------------------------------------------------------
# Configuration du logger
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("air-quality")


# ---------------------------------------------------------------------------
# Constantes & configuration
# ---------------------------------------------------------------------------
class APIEndpoints:
    """Points de terminaison des APIs externes (centralisés)."""

    GEO = "https://geo.api.gouv.fr/communes"
    WEATHER = "https://api.open-meteo.com/v1/forecast"
    AIR_QUALITY = "https://air-quality-api.open-meteo.com/v1/air-quality"
    WAQI = "https://api.waqi.info/feed/geo:{lat};{lon}/"
    MAPS = "https://api.openrouteservice.org/v2/directions/driving-car"


class Config:
    """Paramètres applicatifs modifiables."""

    # Le token est lu depuis l'environnement en priorité (plus sécurisé)
    WAQI_TOKEN: str = os.getenv(
        "WAQI_TOKEN", "4737ace62fbbf966eaf61cd8b7a2b18bb341174e"
    )
    ORS_API_KEY: str = os.getenv(
        "ORS_API_KEY",
        "eyJvcmciOiI1YjNjZTM1OTc4NTExMTAwMDFjZjYyNDgiLCJpZCI6Ijk2Mjk1MTA1OTkwOTRiNjU4YzgzMjc2ZjM3NmQzZGZjIiwiaCI6Im11cm11cjY0In0=",
    )
    REQUEST_TIMEOUT: int = 8  # secondes
    MAP_ZOOM: int = 13
    CIRCLE_RADIUS_M: int = 3000
    MAP_TILES: str = "CartoDB positron"


# ---------------------------------------------------------------------------
# Modèles de données
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Commune:
    """Représente une commune française avec ses coordonnées."""

    nom: str
    code_departement: str
    population: Optional[int]
    latitude: float
    longitude: float

    @classmethod
    def from_api(cls, payload: dict[str, Any]) -> "Commune":
        lon, lat = payload["centre"]["coordinates"]
        return cls(
            nom=payload["nom"],
            code_departement=payload.get("codeDepartement", "—"),
            population=payload.get("population"),
            latitude=lat,
            longitude=lon,
        )


@dataclass
class AirQualityReport:
    """Agrégat de toutes les mesures pour une commune à un instant donné."""

    commune: Commune
    temperature: str = "N/A"
    wind_speed: str = "N/A"
    wind_direction: float = 0.0
    pm10_real: str = "N/A"
    pm10_forecast: str = "N/A"
    pm25_real: str = "N/A"
    pm25_forecast: str = "N/A"
    no2_real: str = "N/A"
    no2_forecast: str = "pas de prévision"
    ozone_real: str = "N/A"
    ozone_forecast: str = "N/A"
    grass_pollen: str = "N/A"
    birch_pollen: str = "N/A"
    timestamp: datetime = field(default_factory=datetime.now)


# ---------------------------------------------------------------------------
# Client HTTP robuste (retry + timeout + session réutilisée)
# ---------------------------------------------------------------------------
class HTTPClient:
    """Wrapper requests avec retry automatique et timeout par défaut."""

    def __init__(self, timeout: int = Config.REQUEST_TIMEOUT) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        try:
            retry = Retry(
                total=3,
                backoff_factor=0.4,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods=frozenset(["GET"]),
            )
        except TypeError:
            retry = Retry(
                total=3,
                backoff_factor=0.4,
                status_forcelist=(429, 500, 502, 503, 504),
                method_whitelist=frozenset(["GET"]),
            )
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def get_json(self, url: str, params: Optional[dict] = None) -> dict:
        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            logger.warning("Échec de la requête %s : %s", url, exc)
            return {}


# ---------------------------------------------------------------------------
# Services — une classe par source de données (Single Responsibility)
# ---------------------------------------------------------------------------
class GeoService:
    """Résolution nom de commune → coordonnées géographiques."""

    def __init__(self, http: HTTPClient) -> None:
        self.http = http

    def find_commune(self, name: str) -> Optional[Commune]:
        params = {
            "nom": name,
            "fields": "nom,centre,codeDepartement,population",
            "limit": 1,
        }
        data = self.http.get_json(APIEndpoints.GEO, params=params)
        
        if not data:
            logger.error("Commune introuvable : %s", name)
            return None
        return Commune.from_api(data[0])


class WeatherService:
    """Données météo horaires via Open-Meteo."""

    def __init__(self, http: HTTPClient) -> None:
        self.http = http

    def fetch(self, lat: float, lon: float) -> dict:
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m,wind_speed_10m,wind_direction_10m",
            "forecast_days": 1,
        }
        return self.http.get_json(APIEndpoints.WEATHER, params=params).get("hourly", {})


class AirQualityService:
    """Pollution et pollens en temps réel via Open-Meteo."""

    def __init__(self, http: HTTPClient) -> None:
        self.http = http

    def fetch(self, lat: float, lon: float) -> dict:
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": (
                "pm10,pm2_5,nitrogen_dioxide,ozone,"
                "grass_pollen,birch_pollen"
            ),
            "forecast_days": 1,
        }
        return self.http.get_json(
            APIEndpoints.AIR_QUALITY, params=params
        ).get("hourly", {})


class WAQIService:
    """Prévisions de pollution via WAQI."""

    def __init__(self, http: HTTPClient, token: str = Config.WAQI_TOKEN) -> None:
        self.http = http
        self.token = token

    def fetch(self, lat: float, lon: float) -> dict:
        url = APIEndpoints.WAQI.format(lat=lat, lon=lon)
        data = self.http.get_json(url, params={"token": self.token})
        return data.get("data", {})


class MapsService:
    """Itinéraire routier via OpenRouteService (coordonnées lon,lat)."""

    def __init__(self, http: HTTPClient, api_key: str = Config.ORS_API_KEY) -> None:
        self.http = http
        self.api_key = api_key

    def fetch_route(
        self,
        origin_lon: float,
        origin_lat: float,
        dest_lon: float,
        dest_lat: float,
    ) -> dict:
        params = {
            "api_key": self.api_key,
            "start": f"{origin_lon},{origin_lat}",
            "end": f"{dest_lon},{dest_lat}",
        }
        return self.http.get_json(APIEndpoints.MAPS, params=params)


# ---------------------------------------------------------------------------
# Utilitaires d'extraction
# ---------------------------------------------------------------------------
def safe_hour_value(
    series: dict, key: str, hour_index: int, unit: str = ""
) -> str:
    """Extrait la valeur de `key` à l'heure `hour_index`, gère les bornes."""
    values = series.get(key, [])
    if not values:
        return "N/A"
    i = min(hour_index, len(values) - 1)
    value = values[i]
    return f"{value}{unit}" if value is not None else "N/A"


def waqi_forecast(data: dict, pollutant: str) -> str:
    """Moyenne journalière prévue pour un polluant WAQI."""
    daily = data.get("forecast", {}).get("daily", {}).get(pollutant, [])
    if not daily:
        return "N/A"
    avg = daily[0].get("avg")
    return str(avg) if avg is not None else "N/A"


# ---------------------------------------------------------------------------
# Orchestration — construit le rapport complet
# ---------------------------------------------------------------------------
class ReportBuilder:
    """Compose un `AirQualityReport` à partir de tous les services."""

    def __init__(self) -> None:
        http = HTTPClient()
        self.geo = GeoService(http)
        self.weather = WeatherService(http)
        self.air = AirQualityService(http)
        self.waqi = WAQIService(http)

    def build(self, city_name: str) -> Optional[AirQualityReport]:
        commune = self.geo.find_commune(city_name)
        if commune is None:
            return None

        logger.info("📍 %s (%s) — lat=%.4f, lon=%.4f",
                    commune.nom, commune.code_departement,
                    commune.latitude, commune.longitude)

        weather_data = self.weather.fetch(commune.latitude, commune.longitude)
        air_data = self.air.fetch(commune.latitude, commune.longitude)
        waqi_data = self.waqi.fetch(commune.latitude, commune.longitude)

        hour = datetime.now().hour
        wind_dir_series = weather_data.get("wind_direction_10m", [0])
        wind_dir = wind_dir_series[min(hour, len(wind_dir_series) - 1)] or 0

        return AirQualityReport(
            commune=commune,
            temperature=safe_hour_value(weather_data, "temperature_2m", hour, "°C"),
            wind_speed=safe_hour_value(weather_data, "wind_speed_10m", hour, " km/h"),
            wind_direction=float(wind_dir),
            pm10_real=safe_hour_value(air_data, "pm10", hour, " µg/m³"),
            pm10_forecast=waqi_forecast(waqi_data, "pm10"),
            pm25_real=safe_hour_value(air_data, "pm2_5", hour, " µg/m³"),
            pm25_forecast=waqi_forecast(waqi_data, "pm25"),
            no2_real=safe_hour_value(air_data, "nitrogen_dioxide", hour, " µg/m³"),
            # no2_forecast laissé à "pas de prévision" (défaut du dataclass)
            ozone_real=safe_hour_value(air_data, "ozone", hour, " µg/m³"),
            ozone_forecast=waqi_forecast(waqi_data, "o3"),
            grass_pollen=safe_hour_value(air_data, "grass_pollen", hour),
            birch_pollen=safe_hour_value(air_data, "birch_pollen", hour),
        )


# ---------------------------------------------------------------------------
# Rendu HTML — popup stylisée
# ---------------------------------------------------------------------------
class PopupRenderer:
    """Génère le HTML du popup Folium (design épuré et lisible)."""

    # Palette cohérente
    PALETTE = {
        "ink": "#0f172a",        # slate-900
        "muted": "#64748b",      # slate-500
        "line": "#e2e8f0",       # slate-200
        "bg": "#ffffff",
        "panel": "#f8fafc",      # slate-50
        "accent": "#0ea5e9",     # sky-500
        "warn": "#d97706",       # amber-600
        "green": "#059669",      # emerald-600
        "pollen_bg": "#ecfdf5",  # emerald-50
        "air_bg": "#fffbeb",     # amber-50
    }

    @classmethod
    def render(cls, report: AirQualityReport) -> str:
        c = cls.PALETTE
        r = report
        pop = (f"{r.commune.population:,}".replace(",", " ")
               if r.commune.population else "—")

        return f"""
        <div style="
            font-family: -apple-system, 'Segoe UI', system-ui, sans-serif;
            width: 310px; color: {c['ink']};
            background: {c['bg']}; border-radius: 8px; overflow: hidden;">

          <!-- Header -->
          <div style="
              padding: 14px 16px 10px 16px;
              border-bottom: 1px solid {c['line']};">
            <div style="font-size: 11px; letter-spacing: 1.5px;
                        text-transform: uppercase; color: {c['muted']};
                        font-weight: 600;">
              Diagnostic qualité de l'air
            </div>
            <div style="font-size: 20px; font-weight: 700;
                        margin-top: 2px; color: {c['ink']};">
              {r.commune.nom}
            </div>
            <div style="font-size: 12px; color: {c['muted']}; margin-top: 2px;">
              Département {r.commune.code_departement} · {pop} hab. ·
              MAJ {r.timestamp.strftime('%H:%M')}
            </div>
          </div>

          <!-- Météo -->
          <div style="display: grid; grid-template-columns: 1fr 1fr;
                      gap: 1px; background: {c['line']};">
            <div style="background: {c['bg']}; padding: 12px 16px;">
              <div style="font-size: 11px; color: {c['muted']};
                          text-transform: uppercase; letter-spacing: 0.8px;">
                Température
              </div>
              <div style="font-size: 18px; font-weight: 600;
                          color: {c['ink']}; margin-top: 2px;">
                {r.temperature}
              </div>
            </div>
            <div style="background: {c['bg']}; padding: 12px 16px;">
              <div style="font-size: 11px; color: {c['muted']};
                          text-transform: uppercase; letter-spacing: 0.8px;">
                Vent
              </div>
              <div style="font-size: 18px; font-weight: 600;
                          color: {c['ink']}; margin-top: 2px;">
                {r.wind_speed}
              </div>
            </div>
          </div>

          <!-- Pollution -->
          <div style="padding: 14px 16px; background: {c['air_bg']};
                      border-top: 1px solid {c['line']};">
            <div style="font-size: 11px; font-weight: 700;
                        color: {c['warn']}; letter-spacing: 1px;
                        text-transform: uppercase; margin-bottom: 8px;">
              Pollution · Réel / Prévu
            </div>
            {cls._pollutant_row('PM10', r.pm10_real, r.pm10_forecast, c)}
            {cls._pollutant_row('PM2.5', r.pm25_real, r.pm25_forecast, c)}
            {cls._pollutant_row('NO₂', r.no2_real, r.no2_forecast, c)}
            {cls._pollutant_row('O₃', r.ozone_real, r.ozone_forecast, c)}
          </div>

          <!-- Pollens -->
          <div style="padding: 14px 16px; background: {c['pollen_bg']};
                      border-top: 1px solid {c['line']};">
            <div style="font-size: 11px; font-weight: 700;
                        color: {c['green']}; letter-spacing: 1px;
                        text-transform: uppercase; margin-bottom: 8px;">
              Pollens · Temps réel
            </div>
            <div style="display: flex; gap: 16px;">
              <div style="flex: 1;">
                <div style="font-size: 11px; color: {c['muted']};">Graminées</div>
                <div style="font-size: 15px; font-weight: 600;
                            color: {c['ink']};">{r.grass_pollen}</div>
              </div>
              <div style="flex: 1;">
                <div style="font-size: 11px; color: {c['muted']};">Bouleau</div>
                <div style="font-size: 15px; font-weight: 600;
                            color: {c['ink']};">{r.birch_pollen}</div>
              </div>
            </div>
          </div>
        </div>
        """

    @staticmethod
    def _pollutant_row(label: str, real: str, forecast: str,
                       c: dict) -> str:
        return f"""
        <div style="display: flex; justify-content: space-between;
                    align-items: baseline; padding: 4px 0;
                    font-size: 13px;">
          <span style="font-weight: 600; color: {c['ink']};">{label}</span>
          <span style="color: {c['ink']};">
            {real}
            <span style="color: {c['muted']}; font-size: 11px;
                         margin-left: 6px;">({forecast})</span>
          </span>
        </div>
        """


# ---------------------------------------------------------------------------
# Rendu de la carte
# ---------------------------------------------------------------------------
class MapRenderer:
    """Construit la carte Folium avec un marqueur directionnel du vent."""

    @classmethod
    def build(cls, report: AirQualityReport) -> folium.Map:
        location = [report.commune.latitude, report.commune.longitude]

        fmap = folium.Map(
            location=location,
            zoom_start=Config.MAP_ZOOM,
            tiles=Config.MAP_TILES,
            control_scale=True,
        )

        # Marqueur vent : SVG bien meilleur qu'un emoji (crisp à toute taille)
        wind_icon_html = cls._wind_arrow_svg(report.wind_direction)

        folium.Marker(
            location=location,
            icon=folium.DivIcon(
                html=wind_icon_html,
                icon_size=(56, 56),
                icon_anchor=(28, 28),
            ),
            popup=folium.Popup(
                PopupRenderer.render(report),
                max_width=340,
            ),
            tooltip=f"{report.commune.nom} — cliquez pour le diagnostic",
        ).add_to(fmap)

        folium.Circle(
            location=location,
            radius=Config.CIRCLE_RADIUS_M,
            color="#0ea5e9",
            weight=1.5,
            fill=True,
            fill_opacity=0.08,
        ).add_to(fmap)

        return fmap

    @staticmethod
    def _wind_arrow_svg(direction_deg: float) -> str:
        """Flèche SVG orientée selon la direction du vent (vecteur propre)."""
        return f"""
        <div style="transform: rotate({direction_deg}deg);
                    transition: transform 0.4s ease;">
          <svg width="56" height="56" viewBox="0 0 56 56"
               xmlns="http://www.w3.org/2000/svg">
            <circle cx="28" cy="28" r="24"
                    fill="rgba(14,165,233,0.15)"
                    stroke="#0ea5e9" stroke-width="2"/>
            <path d="M28 12 L36 32 L28 27 L20 32 Z"
                  fill="#0ea5e9" stroke="#0369a1" stroke-width="1"
                  stroke-linejoin="round"/>
          </svg>
        </div>
        """


# ---------------------------------------------------------------------------
# Panneau de recherche interactif (injecté dans le HTML généré)
# ---------------------------------------------------------------------------
class SearchControl:
    """Injecte une barre de recherche dans la carte HTML via JavaScript."""

    @classmethod
    def inject(cls, html: str) -> str:
        return html.replace("</body>", cls._html() + "\n</body>")

    @classmethod
    def _html(cls) -> str:
        token = Config.WAQI_TOKEN
        ors_key = Config.ORS_API_KEY
        js = cls._js(token, ors_key)
        return f"""
<style>
#search-panel{{position:fixed;top:16px;left:50%;transform:translateX(-50%);z-index:9999;
  display:flex;flex-wrap:wrap;gap:8px;align-items:center;background:#fff;border-radius:10px;
  padding:10px 14px;box-shadow:0 4px 20px rgba(0,0,0,.18);
  font-family:-apple-system,'Segoe UI',system-ui,sans-serif;max-width:90vw;}}
#city-input{{border:1px solid #e2e8f0;border-radius:6px;padding:8px 12px;
  font-size:14px;width:200px;outline:none;color:#0f172a;}}
#city-input:focus{{border-color:#0ea5e9;}}
#search-btn{{background:#0ea5e9;color:#fff;border:none;border-radius:6px;
  padding:8px 16px;font-size:14px;font-weight:600;cursor:pointer;}}
#search-btn:hover{{background:#0284c7;}}
#search-btn:disabled{{background:#94a3b8;cursor:not-allowed;}}
#pollen-label{{font-size:13px;color:#0f172a;display:flex;align-items:center;
  gap:5px;cursor:pointer;user-select:none;white-space:nowrap;}}
#search-status{{font-size:12px;color:#e11d48;white-space:nowrap;}}
</style>

<div id="search-panel">
  <input id="city-input" type="text" placeholder="Rechercher une ville…" />
  <button id="search-btn">Rechercher</button>
  <label id="pollen-label">
    <input type="checkbox" id="pollen-check" /> Sensible au pollen
  </label>
  <span id="search-status"></span>
</div>

<script>
{js}
</script>"""

    @staticmethod
    def _js(token: str, ors_key: str) -> str:
        return r"""
window.addEventListener('load', function() {
  var marker = null, circle = null, routeLayer = null;
  var TOKEN = '""" + token + r"""';
  var ORS_KEY = '""" + ors_key + r"""';

  function getMap() {
    var keys = Object.keys(window).filter(function(k) {
      return k.startsWith('map_') && window[k] && typeof window[k].setView === 'function';
    });
    if (keys.length) return window[keys[0]];
    var el = document.querySelector('.folium-map');
    return (el && el._leaflet_map) ? el._leaflet_map : null;
  }

  function setStatus(msg) { document.getElementById('search-status').textContent = msg; }

  // Retourne la valeur brute (number | null) à l'heure h
  function numVal(series, key, h) {
    var v = series[key] || [];
    if (!v.length) return null;
    var x = v[Math.min(h, v.length - 1)];
    return (x !== null && x !== undefined) ? parseFloat(x) : null;
  }

  function waqiAvg(waqi, pol) {
    try {
      var d = (((waqi || {}).forecast || {}).daily || {})[pol] || [];
      if (!d.length) return 'N/A';
      var a = d[0].avg;
      return (a !== null && a !== undefined) ? String(a) : 'N/A';
    } catch(e) { return 'N/A'; }
  }

  // ── Calcul du score de sortie ──────────────────────────────────────────────
  function computeScore(temp, wind, precip, pm10, o3, no2, pollen, sensitive) {
    var score = 0, alerts = [];

    // Température
    if (temp !== null) {
      if (temp >= 15 && temp <= 35) score += 3;
      else if (temp > 35) { score -= 2; alerts.push('⚠️ Alerte chaleur'); }
    }

    // Pollution : -1 par seuil + bonus si plusieurs dépassements
    var exceeded = 0;
    if (no2  !== null && no2  > 200) exceeded++;
    if (o3   !== null && o3   > 180) exceeded++;
    if (pm10 !== null && pm10 > 90)  exceeded++;
    score -= exceeded;
    if (exceeded === 2) { score -= 1; alerts.push('⚠️ Pollution élevée');   }
    if (exceeded >= 3)  { score -= 3; alerts.push('🚨 Pollution critique');  }

    // Pluie vs vent (mutuellement exclusifs)
    if (precip !== null && precip > 0) {
      score -= 3;
    } else {
      var w = wind || 0;
      if      (w <= 20)  score += 1;
      else if (w <= 50)  score += 2;
      else if (w <= 100) { score -= 3;  alerts.push('⚠️ Vent fort ('  + Math.round(w) + ' km/h)'); }
      else               { score -= 10; alerts.push('🚨 Vent violent (' + Math.round(w) + ' km/h)'); }
    }

    // Pollen (uniquement si sensible)
    if (sensitive && pollen !== null) {
      if      (pollen < 30)  score += 1;
      else if (pollen <= 60) score -= 1;
      else                   score -= 3;
    }

    return { score: Math.max(0, Math.min(10, score)), alerts: alerts };
  }

  // ── Créneau horaire recommandé (sensibles au pollen) ──────────────────────
  function pollenSlot(wind, deg) {
    var dirs   = ['N','NE','E','SE','S','SO','O','NO'];
    var dLabel = (deg !== null && deg !== undefined)
               ? ' · Vent ' + dirs[Math.round(deg / 45) % 8] : '';
    if (!wind || wind < 15) return '🌅 Avant 10h — pollen peu dispersé en journée' + dLabel;
    if (wind < 40)          return '🌅 7h-10h ou 🌆 18h-20h' + dLabel;
    return '🌅 Avant 8h — vent fort, pollen répandu' + dLabel;
  }

  // ── Ligne d'un polluant dans le popup ─────────────────────────────────────
  function pRow(lbl, real, prev) {
    return '<div style="display:flex;justify-content:space-between;align-items:baseline;padding:4px 0;font-size:13px;">'
      + '<span style="font-weight:600;color:#0f172a;">' + lbl + '</span>'
      + '<span style="color:#0f172a;">' + real
      + '<span style="color:#64748b;font-size:11px;margin-left:6px;">(' + prev + ')</span>'
      + '</span></div>';
  }

  // ── Construction du popup complet ─────────────────────────────────────────
  function buildPopup(com, hw, ha, waqi, sensitive, routeInfo) {
    var h   = new Date().getHours();
    var now = new Date();
    var ts  = now.getHours().toString().padStart(2,'0') + ':' + now.getMinutes().toString().padStart(2,'0');
    var pop = com.population ? com.population.toLocaleString('fr-FR') : '—';

    // Valeurs numériques brutes
    var tempN   = numVal(hw, 'temperature_2m',  h);
    var windN   = numVal(hw, 'wind_speed_10m',   h);
    var precipN = numVal(hw, 'precipitation',    h);
    var dirsArr = hw.wind_direction_10m || [];
    var windDeg = dirsArr.length ? dirsArr[Math.min(h, dirsArr.length - 1)] : null;
    var pm10N   = numVal(ha, 'pm10',             h);
    var pm25N   = numVal(ha, 'pm2_5',            h);
    var no2N    = numVal(ha, 'nitrogen_dioxide', h);
    var o3N     = numVal(ha, 'ozone',            h);
    var grassN  = numVal(ha, 'grass_pollen',     h);
    var birchN  = numVal(ha, 'birch_pollen',     h);
    var totalPollen = (grassN !== null || birchN !== null) ? (grassN || 0) + (birchN || 0) : null;

    // Chaînes affichées
    var temp  = tempN  !== null ? tempN  + '°C'     : 'N/A';
    var wind  = windN  !== null ? windN  + ' km/h'  : 'N/A';
    var pm10r = pm10N  !== null ? pm10N  + ' µg/m³' : 'N/A';
    var pm25r = pm25N  !== null ? pm25N  + ' µg/m³' : 'N/A';
    var no2r  = no2N   !== null ? no2N   + ' µg/m³' : 'N/A';
    var o3r   = o3N    !== null ? o3N    + ' µg/m³' : 'N/A';
    var gP    = grassN !== null ? String(Math.round(grassN)) : 'N/A';
    var bP    = birchN !== null ? String(Math.round(birchN)) : 'N/A';
    var pm10f = waqiAvg(waqi, 'pm10');
    var pm25f = waqiAvg(waqi, 'pm25');
    var o3f   = waqiAvg(waqi, 'o3');

    // ── Score de sortie ──
    var res     = computeScore(tempN, windN, precipN, pm10N, o3N, no2N, totalPollen, sensitive);
    var sc      = res.score;
    var scColor = sc >= 8 ? '#059669' : sc >= 5 ? '#d97706' : sc >= 2 ? '#ea580c' : '#dc2626';
    var scBg    = sc >= 8 ? '#f0fdf4' : sc >= 5 ? '#fffbeb' : sc >= 2 ? '#fff7ed' : '#fef2f2';
    var scEmoji = sc >= 8 ? '🟢' : sc >= 5 ? '🟡' : sc >= 2 ? '🟠' : '🔴';
    var scLabel = sc >= 8 ? 'Conditions idéales' : sc >= 5 ? 'Conditions correctes'
                : sc >= 2 ? 'Sortie déconseillée' : 'Ne pas sortir';

    var scoreSection =
      '<div style="padding:14px 16px;background:' + scBg + ';border-top:3px solid ' + scColor + ';">'
      + '<div style="font-size:11px;font-weight:700;color:#0ea5e9;letter-spacing:1px;text-transform:uppercase;margin-bottom:10px;">Indice de sortie</div>'
      + '<div style="display:flex;align-items:center;gap:14px;">'
      + '<div style="font-size:44px;font-weight:800;line-height:1;color:' + scColor + ';">' + sc + '</div>'
      + '<div>'
      + '<div style="font-size:15px;font-weight:600;color:#0f172a;">' + scEmoji + ' ' + scLabel + '</div>'
      + '<div style="font-size:12px;color:#64748b;margin-top:2px;">/ 10</div>'
      + '</div></div>';

    if (res.alerts.length) {
      scoreSection += '<div style="margin-top:8px;display:flex;flex-direction:column;gap:3px;">';
      res.alerts.forEach(function(a) {
        scoreSection += '<div style="font-size:11px;color:#dc2626;font-weight:500;">' + a + '</div>';
      });
      scoreSection += '</div>';
    }

    if (sensitive && totalPollen !== null) {
      scoreSection += '<div style="margin-top:8px;padding:6px 8px;background:#ecfdf5;border-radius:6px;'
        + 'font-size:11px;color:#059669;font-weight:500;">'
        + 'Créneau recommandé : ' + pollenSlot(windN, windDeg) + '</div>';
    }

    scoreSection += '</div>';

    // ── Section itinéraire (score < 5) ───────────────────────────────────────
    var routeSection = '';
    if (routeInfo && routeInfo.city) {
      var dKm  = Math.round(routeInfo.dist);
      var dMin = Math.round(routeInfo.duration);
      routeSection = '<div style="padding:14px 16px;background:#eff6ff;border-top:3px solid #3b82f6;">'
        + '<div style="font-size:11px;font-weight:700;color:#1d4ed8;letter-spacing:1px;'
        + 'text-transform:uppercase;margin-bottom:8px;">Itinéraire recommandé</div>'
        + '<div style="font-size:13px;color:#0f172a;margin-bottom:4px;">'
        + 'Ville la plus proche avec un bon indice :</div>'
        + '<div style="font-size:16px;font-weight:700;color:#1d4ed8;">' + routeInfo.city
        + ' <span style="font-size:12px;color:#059669;font-weight:600;">'
        + '(score ' + routeInfo.score + '/10)</span></div>'
        + '<div style="font-size:12px;color:#64748b;margin-top:4px;">'
        + dKm + ' km · ~' + dMin + ' min en voiture</div>'
        + '</div>';
    } else if (routeInfo === false) {
      routeSection = '<div style="padding:12px 16px;background:#fef2f2;border-top:1px solid #fecaca;">'
        + '<div style="font-size:12px;color:#dc2626;">'
        + 'Aucune ville avec score ≥ 5 trouvée dans le département.</div>'
        + '</div>';
    }

    // ── Assemblage du popup ──
    return '<div style="font-family:-apple-system,Segoe UI,sans-serif;width:330px;color:#0f172a;background:#fff;border-radius:8px;overflow:hidden;">'
      + scoreSection
      + routeSection
      + '<div style="padding:14px 16px 10px;border-bottom:1px solid #e2e8f0;">'
      + '<div style="font-size:11px;letter-spacing:1.5px;text-transform:uppercase;color:#64748b;font-weight:600;">Diagnostic qualité de l\'air</div>'
      + '<div style="font-size:20px;font-weight:700;margin-top:2px;">' + com.nom + '</div>'
      + '<div style="font-size:12px;color:#64748b;margin-top:2px;">Département ' + (com.codeDepartement || '—') + ' · ' + pop + ' hab. · MAJ ' + ts + '</div>'
      + '</div>'
      + '<div style="display:grid;grid-template-columns:1fr 1fr;gap:1px;background:#e2e8f0;">'
      + '<div style="background:#fff;padding:12px 16px;"><div style="font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:.8px;">Température</div><div style="font-size:18px;font-weight:600;margin-top:2px;">' + temp + '</div></div>'
      + '<div style="background:#fff;padding:12px 16px;"><div style="font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:.8px;">Vent</div><div style="font-size:18px;font-weight:600;margin-top:2px;">' + wind + '</div></div>'
      + '</div>'
      + '<div style="padding:14px 16px;background:#fffbeb;border-top:1px solid #e2e8f0;">'
      + '<div style="font-size:11px;font-weight:700;color:#d97706;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;">Pollution · Réel / Prévu</div>'
      + pRow('PM10', pm10r, pm10f)
      + pRow('PM2.5', pm25r, pm25f)
      + pRow('NO₂', no2r, 'pas de prévision')
      + pRow('O₃', o3r, o3f)
      + '</div>'
      + '<div style="padding:14px 16px;background:#ecfdf5;border-top:1px solid #e2e8f0;">'
      + '<div style="font-size:11px;font-weight:700;color:#059669;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;">Pollens · Temps réel</div>'
      + '<div style="display:flex;gap:16px;">'
      + '<div style="flex:1;"><div style="font-size:11px;color:#64748b;">Graminées</div><div style="font-size:15px;font-weight:600;">' + gP + '</div></div>'
      + '<div style="flex:1;"><div style="font-size:11px;color:#64748b;">Bouleau</div><div style="font-size:15px;font-weight:600;">' + bP + '</div></div>'
      + '</div></div></div>';
  }

  function arrow(deg) {
    return '<div style="transform:rotate(' + deg + 'deg);transition:transform .4s ease;">'
      + '<svg width="56" height="56" viewBox="0 0 56 56" xmlns="http://www.w3.org/2000/svg">'
      + '<circle cx="28" cy="28" r="24" fill="rgba(14,165,233,.15)" stroke="#0ea5e9" stroke-width="2"/>'
      + '<path d="M28 12 L36 32 L28 27 L20 32 Z" fill="#0ea5e9" stroke="#0369a1" stroke-width="1" stroke-linejoin="round"/>'
      + '</svg></div>';
  }

  // ── Distance haversine (km) ───────────────────────────────────────────────
  function haversine(lat1, lon1, lat2, lon2) {
    var R = 6371;
    var dLat = (lat2 - lat1) * Math.PI / 180;
    var dLon = (lon2 - lon1) * Math.PI / 180;
    var a = Math.sin(dLat / 2) * Math.sin(dLat / 2)
          + Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180)
          * Math.sin(dLon / 2) * Math.sin(dLon / 2);
    return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  }

  // ── Commune la plus proche avec score >= 5 ────────────────────────────────
  async function findNearestGoodCity(originLat, originLon, deptCode, excludeNom, sensitive) {
    var resp = await fetch('https://geo.api.gouv.fr/communes?codeDepartement='
      + encodeURIComponent(deptCode)
      + '&fields=nom,centre,codeDepartement,population&limit=20');
    var communes = await resp.json();
    communes = communes.filter(function(c) {
      return c.nom.toLowerCase() !== excludeNom.toLowerCase();
    });
    var h = new Date().getHours();
    var results = await Promise.all(communes.map(async function(c) {
      var clat = c.centre.coordinates[1];
      var clon = c.centre.coordinates[0];
      try {
        var resps = await Promise.all([
          fetch('https://api.open-meteo.com/v1/forecast?latitude=' + clat + '&longitude=' + clon
            + '&hourly=temperature_2m,wind_speed_10m,wind_direction_10m,precipitation&forecast_days=1'),
          fetch('https://air-quality-api.open-meteo.com/v1/air-quality?latitude=' + clat + '&longitude=' + clon
            + '&hourly=pm10,pm2_5,nitrogen_dioxide,ozone,grass_pollen,birch_pollen&forecast_days=1'),
        ]);
        var chw = (await resps[0].json()).hourly || {};
        var cha = (await resps[1].json()).hourly || {};
        var tN  = numVal(chw, 'temperature_2m',   h);
        var wN  = numVal(chw, 'wind_speed_10m',    h);
        var pN  = numVal(chw, 'precipitation',     h);
        var p10 = numVal(cha, 'pm10',              h);
        var o3  = numVal(cha, 'ozone',             h);
        var n2  = numVal(cha, 'nitrogen_dioxide',  h);
        var gP  = numVal(cha, 'grass_pollen',      h);
        var bP  = numVal(cha, 'birch_pollen',      h);
        var pol = (gP !== null || bP !== null) ? (gP || 0) + (bP || 0) : null;
        var sc  = computeScore(tN, wN, pN, p10, o3, n2, pol, sensitive).score;
        return { commune: c, score: sc, lat: clat, lon: clon,
                 dist: haversine(originLat, originLon, clat, clon) };
      } catch(e) { return null; }
    }));
    var good = results.filter(function(r) { return r && r.score >= 5; });
    good.sort(function(a, b) { return a.dist - b.dist; });
    return good.length ? good[0] : null;
  }

  // ── Itinéraire ORS (lon,lat) ──────────────────────────────────────────────
  async function fetchRoute(originLon, originLat, destLon, destLat) {
    var url = 'https://api.openrouteservice.org/v2/directions/driving-car?api_key=' + ORS_KEY
      + '&start=' + originLon + ',' + originLat
      + '&end='   + destLon   + ',' + destLat;
    var resp = await fetch(url);
    return await resp.json();
  }

  async function searchCity() {
    var btn       = document.getElementById('search-btn');
    var city      = document.getElementById('city-input').value.trim();
    var sensitive = document.getElementById('pollen-check').checked;
    if (!city) return;

    btn.disabled = true;
    setStatus('Recherche…');

    try {
      var gResp = await fetch('https://geo.api.gouv.fr/communes?nom=' + encodeURIComponent(city) + '&fields=nom,centre,codeDepartement,population&limit=1');
      var gData = await gResp.json();
      if (!gData.length) { setStatus('Commune introuvable.'); btn.disabled = false; return; }

      var com = gData[0];
      var lat = com.centre.coordinates[1];
      var lon = com.centre.coordinates[0];
      setStatus('Chargement des données…');

      var resps = await Promise.all([
        fetch('https://api.open-meteo.com/v1/forecast?latitude=' + lat + '&longitude=' + lon
          + '&hourly=temperature_2m,wind_speed_10m,wind_direction_10m,precipitation&forecast_days=1'),
        fetch('https://air-quality-api.open-meteo.com/v1/air-quality?latitude=' + lat + '&longitude=' + lon
          + '&hourly=pm10,pm2_5,nitrogen_dioxide,ozone,grass_pollen,birch_pollen&forecast_days=1'),
        fetch('https://api.waqi.info/feed/geo:' + lat + ';' + lon + '/?token=' + TOKEN)
      ]);

      var hw   = (await resps[0].json()).hourly || {};
      var ha   = (await resps[1].json()).hourly || {};
      var waqi = (await resps[2].json()).data   || {};

      var h    = new Date().getHours();
      var dirs = hw.wind_direction_10m || [0];
      var deg  = dirs[Math.min(h, dirs.length - 1)] || 0;

      var lMap = getMap();
      if (!lMap) { setStatus('Carte introuvable — rechargez la page.'); btn.disabled = false; return; }

      if (marker)     lMap.removeLayer(marker);
      if (circle)     lMap.removeLayer(circle);
      if (routeLayer) { lMap.removeLayer(routeLayer); routeLayer = null; }

      // Score anticipé pour décider si on cherche un itinéraire
      var precipA = numVal(hw, 'precipitation',    h);
      var tempA   = numVal(hw, 'temperature_2m',   h);
      var windA   = numVal(hw, 'wind_speed_10m',   h);
      var pm10A   = numVal(ha, 'pm10',             h);
      var o3A     = numVal(ha, 'ozone',            h);
      var no2A    = numVal(ha, 'nitrogen_dioxide', h);
      var grassA  = numVal(ha, 'grass_pollen',     h);
      var birchA  = numVal(ha, 'birch_pollen',     h);
      var polA    = (grassA !== null || birchA !== null) ? (grassA || 0) + (birchA || 0) : null;
      var mainSc  = computeScore(tempA, windA, precipA, pm10A, o3A, no2A, polA, sensitive).score;

      var routeInfo = null;
      if (mainSc < 5 && com.codeDepartement) {
        setStatus('Score faible — recherche d\'une destination proche...');
        try {
          var nearest = await findNearestGoodCity(lat, lon, com.codeDepartement, com.nom, sensitive);
          if (nearest) {
            var routeData = await fetchRoute(lon, lat, nearest.lon, nearest.lat);
            var summary   = routeData.features[0].properties.summary;
            routeInfo = {
              city:     nearest.commune.nom,
              score:    nearest.score,
              dist:     summary.distance / 1000,
              duration: summary.duration / 60,
            };
            routeLayer = L.geoJSON(routeData, {
              style: { color: '#3b82f6', weight: 4, opacity: 0.8 }
            }).addTo(lMap);
          } else {
            routeInfo = false;
          }
        } catch(eRoute) {
          routeInfo = false;
          console.error('[air-quality] route', eRoute);
        }
      }

      marker = L.marker([lat, lon], {
        icon: L.divIcon({ html: arrow(deg), iconSize: [56, 56], iconAnchor: [28, 28], className: '' })
      }).addTo(lMap).bindPopup(buildPopup(com, hw, ha, waqi, sensitive, routeInfo), { maxWidth: 350 }).openPopup();

      circle = L.circle([lat, lon], {
        radius: 3000, color: '#0ea5e9', weight: 1.5, fill: true, fillOpacity: 0.08
      }).addTo(lMap);

      lMap.setView([lat, lon], 13, { animate: true });
      setStatus('');

    } catch(e) {
      setStatus('Erreur : ' + e.message);
      console.error('[air-quality]', e);
    }

    btn.disabled = false;
  }

  document.getElementById('search-btn').addEventListener('click', searchCity);
  document.getElementById('city-input').addEventListener('keydown', function(e) {
    if (e.key === 'Enter') searchCity();
  });
});
"""


# ---------------------------------------------------------------------------
# Façade publique
# ---------------------------------------------------------------------------
def diagnostic_qualite_air(city_name: str) -> Optional[folium.Map]:
    """
    Point d'entrée principal : retourne la carte Folium pour une commune.

    Args:
        city_name: Nom de la commune française.

    Returns:
        Carte Folium prête à l'affichage, ou None si la commune est introuvable.
    """
    if not city_name or not city_name.strip():
        logger.error("Nom de commune vide.")
        return None

    report = ReportBuilder().build(city_name.strip())
    if report is None:
        return None
    return MapRenderer.build(report)


# ---------------------------------------------------------------------------
# Exécution en script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    output = "air_quality_france.html"

    fmap = folium.Map(
        location=[46.5, 2.5],
        zoom_start=6,
        tiles=Config.MAP_TILES,
        control_scale=True,
    )
    fmap.save(output)

    with open(output, "r", encoding="utf-8") as f:
        html = f.read()
    with open(output, "w", encoding="utf-8") as f:
        f.write(SearchControl.inject(html))

    logger.info("✅ Carte interactive générée : %s", output)
    webbrowser.open(output)