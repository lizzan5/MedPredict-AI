from database import (
    initialize_database,
    save_prediction,
    get_history
)

initialize_database()

save_prediction(
    ["itching", "skin rash", "nodal skin eruptions"],
    "Fungal infection",
    76.17
)

print("Prediction saved successfully!")

for record in get_history():
    print(record)