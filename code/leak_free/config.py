from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output" / "leak_free"
INPUT_CSV = DATA_DIR / "Chicago_Final_Dataset.csv"
INPUT_SHA256 = "6BA87F38B571E85701108F6A2DD7790FC3CC91001DF5E0E60D1A8644428F5EB0"

SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
N_CLUSTERS = 100

TARGET = "Risk_Label"
TIME_COLS = ["Hour", "Month", "Weekday", "Is_Weekend", "Is_Peak_Hour"]
NUMERIC_COLS = [
    "Temperature(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
]
BOOL_COLS = ["Crossing", "Junction", "Railway", "Station", "Stop", "Traffic_Signal"]
SPACE_COLS = ["Start_Lat", "Start_Lng"]
WEATHER_COL = "Weather_Simple"

WEATHER_MAPPING = {
    "Clear": "Clear", "Fair": "Clear", "Partly Cloudy": "Clear", "Cloudy": "Clear",
    "Overcast": "Clear", "Scattered Clouds": "Clear", "Mostly Cloudy": "Clear",
    "Mostly Cloudy / Windy": "Clear", "Cloudy / Windy": "Clear",
    "Fair / Windy": "Clear", "Partly Cloudy / Windy": "Clear",
    "Rain": "Rain", "Light Rain": "Rain", "Heavy Rain": "Rain", "Drizzle": "Rain",
    "Light Drizzle": "Rain", "Light Rain / Windy": "Rain", "Rain / Windy": "Rain",
    "Heavy Rain / Windy": "Rain", "Light Drizzle / Windy": "Rain",
    "T-Storm": "Rain", "Thunderstorm": "Rain", "Thunder": "Rain",
    "Light Rain with Thunder": "Rain", "Light Thunderstorms and Rain": "Rain",
    "Thunderstorms and Rain": "Rain", "Heavy T-Storm": "Rain",
    "Heavy Thunderstorms and Rain": "Rain", "Thunder in the Vicinity": "Rain",
    "T-Storm / Windy": "Rain",
    "Snow": "Snow", "Light Snow": "Snow", "Heavy Snow": "Snow",
    "Wintry Mix": "Snow", "Light Snow / Windy": "Snow", "Snow / Windy": "Snow",
    "Blowing Snow / Windy": "Snow", "Light Snow and Sleet": "Snow",
    "Light Snow and Sleet / Windy": "Snow", "Wintry Mix / Windy": "Snow",
    "Light Freezing Drizzle": "Snow", "Light Freezing Rain": "Snow",
    "Light Ice Pellets": "Snow",
    "Fog": "Fog", "Haze": "Fog", "Mist": "Fog", "Smoke": "Fog",
    "Drizzle and Fog": "Fog",
}
