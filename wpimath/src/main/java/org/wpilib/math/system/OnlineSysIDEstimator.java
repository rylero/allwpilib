package org.wpilib.math.system;

import java.util.function.BiFunction;

import org.wpilib.math.estimator.S3UKF;
import org.wpilib.math.linalg.Matrix;
import org.wpilib.math.linalg.VecBuilder;
import org.wpilib.math.numbers.N1;
import org.wpilib.math.numbers.N2;
import org.wpilib.math.numbers.N4;
import org.wpilib.math.util.Nat;

public class OnlineSysIDEstimator {
    S3UKF<N4, N1, N2> s3ukf;
    double posInnovation;
    double velInnovation;

    BiFunction<Matrix<N4, N1>, Matrix<N1, N1>, Matrix<N2, N1>> h = (x, u) -> {
        return VecBuilder.fill(x.get(0, 0), x.get(1, 0));
    };
    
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

    public double getKV() {
        return s3ukf.getXhat().get(2, 0);
    }

    public double getKA() {
        return s3ukf.getXhat().get(3, 0);
    }

    public double getLatsetPosInnovation() {
        return posInnovation;
    }
    
    public double getLatsetVelInnovation() {
        return velInnovation;
    }
}
