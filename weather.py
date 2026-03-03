import requests

def get_weather(api_key, lat, lon):
    url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={api_key}&lang=tr"
    response = requests.get(url)
    data = response.json()

    main_weather = data["weather"][0]["main"]
    temp_kelvin = data["main"]["temp"]
    temp_celsius = temp_kelvin - 273.15

    if main_weather == "Clouds":
        if temp_celsius < 18:
            return "Bulutlu Soğuk"
        else:
            return "Bulutlu Sıcak"
    return main_weather

