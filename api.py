from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from model_utils import predict

app = FastAPI(title="Airline Passenger Satisfaction API")

# predictor.html is served from a different origin (or opened as a file), so allow cross-origin calls
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def rating(alias):
    return Field(3, ge=0, le=5, alias=alias)


class Passenger(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    gender: Literal["Male", "Female"] = Field("Male", alias="Gender")
    customer_type: Literal["Returning", "First-time"] = Field("Returning", alias="Customer Type")
    type_of_travel: Literal["Business", "Personal"] = Field("Business", alias="Type of Travel")
    travel_class: Literal["Business", "Economy", "Economy Plus"] = Field("Business", alias="Class")
    age: int = Field(35, ge=0, le=120, alias="Age")
    flight_distance: int = Field(1000, ge=0, alias="Flight Distance")
    departure_delay: int = Field(0, ge=0, alias="Departure Delay")
    arrival_delay: int = Field(0, ge=0, alias="Arrival Delay")

    time_convenience: int = rating("Departure and Arrival Time Convenience")
    online_booking: int = rating("Ease of Online Booking")
    check_in: int = rating("Check-in Service")
    online_boarding: int = rating("Online Boarding")
    gate_location: int = rating("Gate Location")
    on_board_service: int = rating("On-board Service")
    seat_comfort: int = rating("Seat Comfort")
    leg_room: int = rating("Leg Room Service")
    cleanliness: int = rating("Cleanliness")
    food_and_drink: int = rating("Food and Drink")
    in_flight_service: int = rating("In-flight Service")
    wifi: int = rating("In-flight Wifi Service")
    entertainment: int = rating("In-flight Entertainment")
    baggage_handling: int = rating("Baggage Handling")


@app.get("/")
def root():
    return {
        "message": "Welcome to the Airline Passenger Satisfaction API. POST passenger details to /predict.",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_satisfaction(passenger: Passenger):
    prediction, probability = predict(passenger.model_dump(by_alias=True))
    satisfied = prediction == 1
    return {
        "prediction": "Satisfied" if satisfied else "Neutral or Dissatisfied",
        "satisfied": satisfied,
        "confidence": probability if satisfied else 1 - probability,
    }
