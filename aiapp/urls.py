from django.urls import path
from .views import temperature_full_analytics_view,humidity_analytics_view,temp_humidity_analytics_view,trip_health_analytics_view,route_health_analytics_view,battery_analytics_view,battery_ai_insights_view

urlpatterns = [
    path(
        "temperature-analytics/",
        temperature_full_analytics_view,
        name="temperature-analytics",
    ),
    path(
        "humidity-analytics/",
        humidity_analytics_view,
        name="humidity-analytics",
    ),
    path(
        "temp-humidity-analytics/",
        temp_humidity_analytics_view,
        name="temp-humidity-analytics"
    ),
    path(
        "trip-health-analytics/",
        trip_health_analytics_view,
        name="trip-health-analytics",
    ),
    path(
        "route-health-analytics/",
        route_health_analytics_view,
        name="route-health-analytics",
    ),
    path(
        "battery-analytics/",
        battery_analytics_view,
        name="battery-analytics",
    ),
    path(
        "battery-ai-insights/",
        battery_ai_insights_view,
        name="battery-ai-insights",
    ),
]
