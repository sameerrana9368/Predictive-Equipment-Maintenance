
import joblib
import pandas as pd


# --------------------------------------------------
# 1. LOAD SAVED MODEL AND PREPROCESSING OBJECTS
# --------------------------------------------------

model = joblib.load("best_machine_failure_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")
scaler = joblib.load("scaler.pkl")


# --------------------------------------------------
# 2. MACHINE INPUT
# --------------------------------------------------

print("\n====================================")
print(" MACHINE FAILURE PREDICTION SYSTEM")
print("====================================")

try:

    machine_type = input(
        "\nEnter machine type (L, M, H): "
    ).strip().upper()

    if machine_type not in ["L", "M", "H"]:
        raise ValueError("Machine type must be L, M or H.")

    air_temp = float(
        input("Enter air temperature (K): ")
    )

    process_temp = float(
        input("Enter process temperature (K): ")
    )

    speed = int(
        input("Enter rotational speed (rpm): ")
    )

    torque = float(
        input("Enter torque (Nm): ")
    )

    tool_wear = int(
        input("Enter tool wear (minutes): ")
    )

    if not 250 <= air_temp <= 350:
        raise ValueError("Air temperature must be between 250 and 350 K.")

    if not 250 <= process_temp <= 400:
        raise ValueError("Process temperature must be between 250 and 400 K.")

    if speed <= 0 or torque < 0 or tool_wear < 0:
        raise ValueError("Machine parameters cannot be negative or zero where inappropriate.")


    # --------------------------------------------------
    # 3. CREATE INPUT DATAFRAME
    # --------------------------------------------------

    machine_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])


    # --------------------------------------------------
    # 4. PREPROCESS INPUT DATA
    # --------------------------------------------------

    processed_data = preprocessor.transform(machine_data)

    scaled_data = scaler.transform(processed_data)


    # --------------------------------------------------
    # 5. PREDICT MACHINE FAILURE
    # --------------------------------------------------

    prediction = model.predict(scaled_data)

    probability = model.predict_proba(scaled_data)

    failure_probability = probability[0][1] * 100


    # --------------------------------------------------
    # 6. DETERMINE RISK LEVEL
    # --------------------------------------------------

    if failure_probability < 30:
        risk_level = "LOW"

    elif failure_probability < 60:
        risk_level = "MEDIUM"

    else:
        risk_level = "HIGH"


    # --------------------------------------------------
    # 7. DISPLAY RESULTS
    # --------------------------------------------------

    print("\n====================================")
    print("          PREDICTION RESULT")
    print("====================================")

    print(
        f"Failure Probability: {failure_probability:.2f}%"
    )

    print(
        f"Risk Level: {risk_level}"
    )

    if prediction[0] == 1:

        print("\nWARNING: Machine failure predicted!")

    else:

        print("\nMachine is predicted to operate normally.")

    print("====================================")


except ValueError as e:

    print("\nInvalid Input:", e)

except Exception as e:

    print("\nPrediction Error:", e)
