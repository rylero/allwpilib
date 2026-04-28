package org.wpilib.math.system;

import java.util.function.BiFunction;

import org.wpilib.math.estimator.S3UKF;
import org.wpilib.math.linalg.Matrix;
import org.wpilib.math.linalg.VecBuilder;
import org.wpilib.math.numbers.N1;
import org.wpilib.math.numbers.N2;
import org.wpilib.math.numbers.N4;
import org.wpilib.math.util.Nat;

/**
 * Estimates the velocity feedforward gains (kV and kA) of a DC motor system online using a
 * Scaled Spherical Simplex Unscented Kalman Filter (S3UKF).
 *
 * <p>The estimator models a drivetrain or mechanism as a linear velocity system:
 *
 * <pre>
 *   a = (V - kV * v) / kA
 * </pre>
 *
 * where {@code V} is the applied voltage, {@code v} is the current velocity, {@code a} is the
 * resulting acceleration, and {@code kV} and {@code kA} are the feedforward gains to estimate.
 *
 * <p>The state vector is {@code [position, velocity, kV, kA]^T}. Position and velocity
 * measurements are fused each timestep to converge kV and kA toward their true values while the
 * mechanism is being driven.
 *
 * <p>Innovation residuals (the difference between predicted and measured position/velocity) are
 * available after each update and can be used to monitor filter health.
 *
 * <p>Gains are clamped to physically meaningful values (non-negative) after each update step.
 */
public class OnlineSysIDEstimator {
    S3UKF<N4, N1, N2> s3ukf;
    double posInnovation;
    double velInnovation;

    /**
     * Measurement model: outputs {@code [position, velocity]^T} from the state vector.
     */
    BiFunction<Matrix<N4, N1>, Matrix<N1, N1>, Matrix<N2, N1>> h = (x, u) -> {
        return VecBuilder.fill(x.get(0, 0), x.get(1, 0));
    };

    /**
     * Process model: computes the state derivative {@code [vel, accel, 0, 0]^T}.
     *
     * <p>kV and kA are modeled as constants (their derivatives are zero). Acceleration is derived
     * from the motor equation {@code a = (V - kV * v) / kA}. A minimum value is enforced on kA
     * to avoid division by zero.
     */
    BiFunction<Matrix<N4, N1>, Matrix<N1, N1>, Matrix<N4, N1>> f = (x, u) -> {
        double vel = x.get(1, 0);
        double kv = x.get(2, 0);
        double ka = x.get(3, 0);
        double voltage = u.get(0, 0);

        if (Math.abs(ka) < 1e-9) ka = 1e-9;

        // Calculate acceleration: (V - kv * v) / ka
        double accel = (voltage - (kv * vel)) / ka;

        return VecBuilder.fill(
            vel,
            accel,
            0.0,
            0.0
        );
    };

    /**
     * Constructs an OnlineSysIDEstimator.
     *
     * @param initialPosition the initial position of the mechanism (meters or other consistent
     *     units)
     * @param initialVelocity the initial velocity of the mechanism (units/second)
     */
    public OnlineSysIDEstimator(double initialPosition, double initialVelocity) {
        s3ukf = new S3UKF<N4, N1, N2>(
            Nat.N4(), 
            Nat.N2(), 
            f, 
            h, 
            VecBuilder.fill(0.01, 0.01, 0.001, 0.001), 
            VecBuilder.fill(0.01, 0.01),
            0.02
        );

        s3ukf.setXhat(VecBuilder.fill(initialPosition, initialVelocity, 0.1, 0.01));
    }

    /**
     * Runs one predict-correct cycle of the filter.
     *
     * <p>Call this once per robot loop iteration (every 20 ms) while the mechanism is being driven.
     * The filter will converge on kV and kA as more measurements are incorporated.
     *
     * @param voltage the voltage applied to the motor this timestep (volts)
     * @param position the measured position of the mechanism this timestep
     * @param velocity the measured velocity of the mechanism this timestep
     */
    public void update(double voltage, double position, double velocity) {
        s3ukf.predict(VecBuilder.fill(voltage), 0.02);
        s3ukf.correct(VecBuilder.fill(voltage), VecBuilder.fill(position, velocity));

        var state = s3ukf.getXhat();
        posInnovation = position - state.get(0, 0);
        velInnovation = velocity - state.get(1, 0);

        double cleanKv = Math.max(0, state.get(2, 0));
        double cleanKa = Math.max(1e-9, state.get(3, 0));
        s3ukf.setXhat(VecBuilder.fill(state.get(0,0), state.get(1,0), cleanKv, cleanKa));
    }

    /**
     * Returns the current estimate of kV (velocity feedforward gain).
     *
     * @return estimated kV (volts / (units/second))
     */
    public double getKV() {
        return s3ukf.getXhat().get(2, 0);
    }

    /**
     * Returns the current estimate of kA (acceleration feedforward gain).
     *
     * @return estimated kA (volts / (units/second²))
     */
    public double getKA() {
        return s3ukf.getXhat().get(3, 0);
    }

    /**
     * Returns the position innovation (measurement residual) from the most recent update.
     *
     * <p>Innovation is defined as {@code measured - predicted}. Large or growing innovations may
     * indicate model mismatch or sensor noise issues.
     *
     * @return position innovation (same units as position)
     */
    public double getLatsetPosInnovation() {
        return posInnovation;
    }
    
    /**
     * Returns the velocity innovation (measurement residual) from the most recent update.
     *
     * <p>Innovation is defined as {@code measured - predicted}. Large or growing innovations may
     * indicate model mismatch or sensor noise issues.
     *
     * @return velocity innovation (same units as velocity)
     */
    public double getLatsetVelInnovation() {
        return velInnovation;
    }
}
