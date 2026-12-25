"""Define data modles for the churn analysis pipeline."""

from pydantic import BaseModel, Field, field_validator


class CustomerRecord(BaseModel):
    """Validade and transform raw CSV customer records for SQLite database loading.

    Raises:
        ValueError: If a field value dont follow the specified record pattern.
        TypeError: If a field receive an unsupported data type.
    """

    customer_id: str = Field(alias="customerID")
    gender: str
    senior_citizen: bool = Field(alias="SeniorCitizen")
    partner: bool = Field(alias="Partner")
    dependents: bool = Field(alias="Dependents")
    tenure: float = Field(ge=0)
    phone_service: bool = Field(alias="PhoneService")
    multiple_lines: str = Field(alias="MultipleLines")
    internet_services: str = Field(alias="InternetService")
    online_security: bool = Field(alias="OnlineSecurity")
    online_backup: bool = Field(alias="OnlineBackup")
    device_protection: bool = Field(alias="DeviceProtection")
    tech_support: bool = Field(alias="TechSupport")
    streaming_tv: bool = Field(alias="StreamingTV")
    streaming_movies: bool = Field(alias="StreamingMovies")
    contract: str = Field(alias="Contract")
    paper_less_billing: bool = Field(alias="PaperlessBilling")
    payment_method: str = Field(alias="PaymentMethod")
    monthly_charges: float = Field(alias="MonthlyCharges", ge=0)
    total_charges: float | None = Field(alias="TotalCharges", ge=0)
    churn: bool = Field(alias="Churn")

    @field_validator("senior_citizen", mode="before")
    @classmethod
    def _transform_0_1_to_true_false(cls, value: bool | int) -> bool:
        """Convert 0 and 1 to booleans, preserving boolean inputs.

        Args:
            value: Value from the raw customer record.

        Returns:
            The corresponding boolean value.

        Raises:
            ValueError: If value is not 0 or 1.
        """
        if isinstance(value, bool):
            return value

        if value == 0:
            return False
        elif value == 1:
            return True
        else:
            raise ValueError(f"Value must to be 0 or 1.\nValue: {value}")

    @field_validator(
        "partner",
        "dependents",
        "phone_service",
        "paper_less_billing",
        "churn",
        mode="before",
    )
    @classmethod
    def _transform_yes_no_to_true_false(cls, value: str | bool) -> bool:
        """Convert yes/no strings or booleans to boolean values.

        Args:
            value: Value from the raw customer record.

        Returns:
            The corresponding boolean value.

        Raises:
            ValueError: If a string is not yes or no.
            TypeError: If value is not a string or boolean.
        """
        if isinstance(value, bool):
            return value

        if isinstance(value, str):
            strip_value = value.strip().lower()
            if strip_value == "yes":
                return True
            elif strip_value == "no":
                return False
            else:
                raise ValueError(f"Value has to be 'yes' or 'no': {value}")
        raise TypeError("Value must be a string or boolean.")

    @field_validator(
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies",
        mode="before",
    )
    @classmethod
    def _transform_yes_no_notinternetservice_to_true_false(
        cls, value: str | bool
    ) -> bool:
        """Convert supported service values to booleans.

        Args:
            value: Service value from the raw customer record.

        Returns:
            True for yes, or False for no and no internet service.

        Raises:
            ValueError: If a string is not a supported service value.
            TypeError: If value is not a string or boolean.
        """
        if isinstance(value, bool):
            return value

        if isinstance(value, str):
            strip_value = value.strip().lower()
            if strip_value == "yes":
                return True
            elif strip_value in ("no", "no internet service"):
                return False
            else:
                raise ValueError(
                    f"Value has to be 'yes', 'no' or 'no internet service'.\nValue: {value}"
                )
        raise TypeError("Value must be a string or boolean")

    @field_validator("total_charges", mode="before")
    @classmethod
    def _transform_empty_values_to_none(cls, value: str | float | None) -> float | None:
        """Convert empty strings to None and numeric strings to floats.

        Args:
            value: Total charges value from the raw customer record.

        Returns:
            A float value or None for an empty value.

        Raises:
            ValueError: If a non-empty string cannot be converted to a float.
            TypeError: If value is not a string, float, or None.
        """
        if value is None or isinstance(value, float):
            return value

        if isinstance(value, str):
            strip_value = value.strip()
            if strip_value == "":
                return None
            try:
                return float(strip_value)
            except ValueError:
                raise ValueError(f"Cannot convert {value} to float.") from None

        raise TypeError(f"{value} must to be a string, float or None.")
