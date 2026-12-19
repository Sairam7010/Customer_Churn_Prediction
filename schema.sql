CREATE TABLE IF NOT EXISTS predictions (
    id BIGSERIAL PRIMARY KEY,
    gender TEXT NOT NULL,
    tenure INTEGER NOT NULL,
    contract TEXT NOT NULL,
    monthly_charges NUMERIC NOT NULL,
    total_charges NUMERIC NOT NULL,
    churn_probability DOUBLE PRECISION NOT NULL CHECK (churn_probability BETWEEN 0 AND 100),
    prediction TEXT NOT NULL CHECK (prediction IN ('Churn','Stay')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
