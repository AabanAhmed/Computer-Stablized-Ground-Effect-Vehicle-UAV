#pragma once

#include <Eigen/Dense>
#include <cmath>

class ekf {
    Eigen::Matrix<double, 9, 1> x = Eigen::Matrix<double, 9, 1>::Zero();
    Eigen::Matrix<double, 9, 9> p = Eigen::Matrix<double, 9, 9>::Zero();
    Eigen::Matrix<double, 9, 9> f = Eigen::Matrix<double, 9, 9>::Zero();
    Eigen::Matrix<double, 9, 9> qRate = Eigen::Matrix<double, 9, 9>::Zero();

    Eigen::Matrix<double, 1, 9> hSonar = Eigen::Matrix<double, 1, 9>::Zero();
    Eigen::Matrix<double, 1, 1> rSonar = Eigen::Matrix<double, 1, 1>::Zero();

    Eigen::Matrix<double, 1, 9> hPitot = Eigen::Matrix<double, 1, 9>::Zero();
    Eigen::Matrix<double, 1, 1> rPitot = Eigen::Matrix<double, 1, 1>::Zero();

    Eigen::Matrix<double, 3, 9> hIMU = Eigen::Matrix<double, 3, 9>::Zero();
    Eigen::Matrix<double, 3, 3> rIMU = Eigen::Matrix<double, 3, 3>::Zero();

    Eigen::Matrix<double, 2, 9> hAtt = Eigen::Matrix<double, 2, 9>::Zero();
    Eigen::Matrix<double, 2, 2> rAtt = Eigen::Matrix<double, 2, 2>::Zero();

public:
    ekf() {
        setupMatrices();
        reset(Eigen::Matrix<double, 9, 1>::Zero());
    }

    explicit ekf(const Eigen::Matrix<double, 9, 1>& x0) {
        setupMatrices();
        reset(x0);
    }

    void reset(const Eigen::Matrix<double, 9, 1>& x0) {
        x = x0;
        p.setZero();
        p(0, 0) = 0.25;  // u
        p(1, 1) = 0.05;  // v
        p(2, 2) = 0.10;  // w
        p(3, 3) = 0.01;  // p
        p(4, 4) = 0.01;  // q
        p(5, 5) = 0.01;  // r
        p(6, 6) = 0.02;  // phi
        p(7, 7) = 0.02;  // theta
        p(8, 8) = 0.05;  // h
    }

    void predict(double dt) {
        double u = x(0);
        double v = x(1);
        double w = x(2);
        double pRate = x(3);
        double qRateBody = x(4);
        double roll = x(6);
        double pitch = x(7);
        double height = x(8);

        double sPhi = std::sin(roll);
        double cPhi = std::cos(roll);
        double sTheta = std::sin(pitch);
        double cTheta = std::cos(pitch);

        //damping
        constexpr double Yv = -0.5392;
        constexpr double Zw = -4.5486;


        x(1) = v + (Yv * v + 9.81 * roll) * dt;
        x(2) = w + (Zw * w + u * qRateBody) * dt;
        x(6) = roll + pRate * dt;
        x(7) = pitch + qRateBody * dt;
        x(8) = height + (u * sTheta - v * sPhi * cTheta - w * cPhi * cTheta) * dt;

        f.setIdentity();
        f(1, 1) = 1.0 + Yv * dt;
        f(1, 6) = 9.81 * dt;

        f(2, 2) = 1.0 + Zw * dt;
        f(2, 4) = u * dt;

        f(6, 3) = dt;
        f(7, 4) = dt;

        f(8, 0) = sTheta * dt;
        f(8, 1) = -sPhi * cTheta * dt;
        f(8, 2) = -cPhi * cTheta * dt;
        f(8, 6) = (-v * cPhi * cTheta + w * sPhi * cTheta) * dt;
        f(8, 7) = (u * cTheta + v * sPhi * sTheta + w * cPhi * sTheta) * dt;

        p = f * p * f.transpose() + qRate * dt;
    }

    void updateSonar(double z) {
        double cPhi = std::cos(x(6));
        double cTheta = std::cos(x(7));
        double denom = cPhi * cTheta;
        if (std::abs(denom) < 0.5) return;

        double y = z - (x(8) / denom);

        hSonar.setZero();
        hSonar(0, 6) = (x(8) * std::sin(x(6))) / (cPhi * cPhi * cTheta);
        hSonar(0, 7) = (x(8) * std::sin(x(7))) / (cPhi * cTheta * cTheta);
        hSonar(0, 8) = 1.0 / denom;

        Eigen::Matrix<double, 1, 1> S = hSonar * p * hSonar.transpose() + rSonar;
        if ((y * y) / S(0, 0) > 16.0) return; //rejection

        Eigen::Matrix<double, 9, 1> K = p * hSonar.transpose() * S.inverse();
        x += K * y;

        Eigen::Matrix<double, 9, 9> I_KH = Eigen::Matrix<double, 9, 9>::Identity() - K * hSonar;
        p = I_KH * p * I_KH.transpose() + K * rSonar * K.transpose();
    }

    void updatePitot(double z) {
        double y = z - x(0);
        Eigen::Matrix<double, 1, 1> S = hPitot * p * hPitot.transpose() + rPitot;

        Eigen::Matrix<double, 9, 1> K = p * hPitot.transpose() * S.inverse();
        x += K * y;

        Eigen::Matrix<double, 9, 9> I_KH = Eigen::Matrix<double, 9, 9>::Identity() - K * hPitot;
        p = I_KH * p * I_KH.transpose() + K * rPitot * K.transpose();
    }

    void updateIMU(const Eigen::Vector3d& z) {
        Eigen::Vector3d y = z - hIMU * x;
        Eigen::Matrix<double, 3, 3> S = hIMU * p * hIMU.transpose() + rIMU;

        Eigen::Matrix<double, 9, 3> K = p * hIMU.transpose() * S.inverse();
        x += K * y;

        Eigen::Matrix<double, 9, 9> I_KH = Eigen::Matrix<double, 9, 9>::Identity() - K * hIMU;
        p = I_KH * p * I_KH.transpose() + K * rIMU * K.transpose();
    }

    void updateAttitude(const Eigen::Vector2d& z) {
        Eigen::Vector2d y = z - hAtt * x;
        Eigen::Matrix<double, 2, 2> S = hAtt * p * hAtt.transpose() + rAtt;

        Eigen::Matrix<double, 9, 2> K = p * hAtt.transpose() * S.inverse();
        x += K * y;

        Eigen::Matrix<double, 9, 9> I_KH = Eigen::Matrix<double, 9, 9>::Identity() - K * hAtt;
        p = I_KH * p * I_KH.transpose() + K * rAtt * K.transpose();
    }

    Eigen::Matrix<double, 9, 1> getstate() const {
        return x;
    }

private:
    void setupMatrices() {
        // Continuous-time process noise spectral density
        qRate.setZero();
        qRate(0, 0) = 0.08;  //u
        qRate(1, 1) = 0.02;  //v
        qRate(2, 2) = 0.15;  //w
        qRate(3, 3) = 0.05;  //p
        qRate(4, 4) = 0.05;  //q
        qRate(5, 5) = 0.05;  //r
        qRate(6, 6) = 0.002; //phi
        qRate(7, 7) = 0.002; //theta
        qRate(8, 8) = 0.005; //h

        hSonar.setZero();
        hSonar(0, 8) = 1.0;
        rSonar(0, 0) = 0.0008; // ~0.028m std dev

        hPitot.setZero();
        hPitot(0, 0) = 1.0;
        rPitot(0, 0) = 0.045;  // ~0.21m/s std dev

        hIMU.setZero();
        hIMU(0, 3) = 1.0;
        hIMU(1, 4) = 1.0;
        hIMU(2, 5) = 1.0;
        rIMU = Eigen::Matrix<double, 3, 3>::Identity() * 0.0002;

        hAtt.setZero();
        hAtt(0, 6) = 1.0;
        hAtt(1, 7) = 1.0;
        rAtt = Eigen::Matrix<double, 2, 2>::Identity() * 0.001;
    }
};
