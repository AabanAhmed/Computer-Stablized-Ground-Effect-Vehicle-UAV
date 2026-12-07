#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cstddef>
#include "types.h"

class lqr {
    static constexpr int M = 4;
    static constexpr std::size_t numSpeeds = 4;
    static constexpr std::size_t numHeights = 4;

    std::array<double, numSpeeds> speedGrid = {10.0, 15.0, 20.0, 25.0};
    std::array<double, numHeights> heightGrid = {0.15, 0.25, 0.50, 1.00};

    std::array<std::array<Eigen::Matrix<double, M, 9>, numHeights>, numSpeeds> kTable;
    std::array<std::array<Eigen::Matrix<double, M, 1>, numHeights>, numSpeeds> uTrimTable;

    //LQI
    double intH = 0.0;
    double intPhi = 0.0;

public:
    lqr() {
        //state weights [u, v, w, p, q, r, phi, theta, h]
        Eigen::Matrix<double, 9, 9> Q = Eigen::Matrix<double, 9, 9>::Zero();
        Q(0, 0) = 2.5;
        Q(1, 1) = 0.05;
        Q(2, 2) = 0.6;
        Q(3, 3) = 1.5;
        Q(4, 4) = 0.5;
        Q(5, 5) = 0.1;
        Q(6, 6) = 30.0;
        Q(7, 7) = 1.0;
        Q(8, 8) = 15.0;

        Eigen::Matrix<double, M, M> R = Eigen::Matrix<double, M, M>::Zero();
        R(0, 0) = 0.20;
        R(1, 1) = 4.0;
        R(2, 2) = 4.0;
        R(3, 3) = 0.15;

        for (std::size_t i = 0; i < numSpeeds; i++) {
            for (std::size_t j = 0; j < numHeights; j++) {
                kTable[i][j].setZero();
                uTrimTable[i][j].setZero();

                double U0 = speedGrid[i];
                double h0 = heightGrid[j];
                double speedScale = U0 / 15.0;
                double qScale = speedScale * speedScale;
                double geScale = 0.25 / h0;

                Eigen::Matrix<double, 9, 9> A = Eigen::Matrix<double, 9, 9>::Zero();
                A(6, 3) = 1.0;
                A(7, 4) = 1.0;
                A(8, 2) = -1.0;
                A(8, 7) = U0;
                A(0, 7) = -9.81;
                A(1, 6) = 9.81;
                A(1, 5) = -U0;
                A(2, 4) = U0;

                A(0, 0) = -0.2199 * speedScale;
                A(1, 1) = -0.5392 * speedScale;
                A(2, 0) = -0.9544 * speedScale;
                A(2, 2) = -4.5486 * speedScale;
                A(2, 8) = 3.7867 * geScale;
                A(3, 1) = -1.5244 * speedScale;
                A(3, 3) = -3.7568 * speedScale;
                A(4, 2) = -38.7394 * speedScale;
                A(4, 4) = -3.6363 * speedScale;
                A(4, 8) = -8.2623 * geScale;
                A(5, 1) = 1.1185 * speedScale;
                A(5, 5) = -1.1905 * speedScale;

                Eigen::Matrix<double, 9, M> B = Eigen::Matrix<double, 9, M>::Zero();
                B(0, 0) = 4.8907;
                B(3, 1) = 2.1885 * qScale;
                B(3, 2) = -2.1885 * qScale;
                B(4, 1) = 35.156 * qScale;
                B(4, 2) = 35.156 * qScale;
                B(5, 3) = 9.4572 * qScale;

                uTrimTable[i][j](0) = 0.337 * qScale;
                kTable[i][j] = solveDARE(A, B, Q, R, 0.01);
            }
        }
    }

    void reset() {
        intH = 0.0;
        intPhi = 0.0;
    }

    ControlOutput compute(const Eigen::Matrix<double, 9, 1>& x, const Eigen::Matrix<double, 9, 1>& xGoal) {
        Eigen::Matrix<double, M, 9> K = interpolateK(x(0), x(8));
        Eigen::Matrix<double, M, 1> uTrim = interpolateUTrim(xGoal(0), xGoal(8));

        constexpr double dt = 0.01;
        intH = std::clamp(intH + (x(8) - xGoal(8)) * dt, -0.25, 0.25);
        intPhi = std::clamp(intPhi + (x(6) - xGoal(6)) * dt, -0.35, 0.35);

        Eigen::Matrix<double, M, 1> u = uTrim - K * (x - xGoal);

        double uIntEle = -0.35 * intH;
        double uIntRoll = -0.65 * intPhi;
        double uIntRud = -0.90 * intPhi;

        constexpr double maxDeflection = 0.436;
        ControlOutput out;
        out.throttle = std::clamp(u(0), 0.0, 1.0);
        out.tailerons.left = std::clamp(u(1) + uIntEle + uIntRoll, -maxDeflection, maxDeflection);
        out.tailerons.right = std::clamp(u(2) + uIntEle - uIntRoll, -maxDeflection, maxDeflection);
        out.rudder = std::clamp(u(3) + uIntRud, -maxDeflection, maxDeflection);
        return out;
    }

private:
    void getGridIndices(double speed, double height, std::size_t& i, std::size_t& j, double& alpha, double& beta) const {
        double s = std::clamp(speed, speedGrid.front(), speedGrid.back());
        double h = std::clamp(height, heightGrid.front(), heightGrid.back());

        i = 0;
        while (i < numSpeeds - 2 && s > speedGrid[i + 1]) i++;

        j = 0;
        while (j < numHeights - 2 && h > heightGrid[j + 1]) j++;

        alpha = (s - speedGrid[i]) / (speedGrid[i + 1] - speedGrid[i]);
        beta = (h - heightGrid[j]) / (heightGrid[j + 1] - heightGrid[j]);
    }

    Eigen::Matrix<double, M, 9> interpolateK(double speed, double height) const {
        std::size_t i, j;
        double alpha, beta;
        getGridIndices(speed, height, i, j, alpha, beta);

        Eigen::Matrix<double, M, 9> kLow = (1.0 - alpha) * kTable[i][j] + alpha * kTable[i + 1][j];
        Eigen::Matrix<double, M, 9> kHigh = (1.0 - alpha) * kTable[i][j + 1] + alpha * kTable[i + 1][j + 1];
        return (1.0 - beta) * kLow + beta * kHigh;
    }

    Eigen::Matrix<double, M, 1> interpolateUTrim(double speed, double height) const {
        std::size_t i, j;
        double alpha, beta;
        getGridIndices(speed, height, i, j, alpha, beta);

        Eigen::Matrix<double, M, 1> uLow = (1.0 - alpha) * uTrimTable[i][j] + alpha * uTrimTable[i + 1][j];
        Eigen::Matrix<double, M, 1> uHigh = (1.0 - alpha) * uTrimTable[i][j + 1] + alpha * uTrimTable[i + 1][j + 1];
        return (1.0 - beta) * uLow + beta * uHigh;
    }

    Eigen::Matrix<double, M, 9> solveDARE(const Eigen::Matrix<double, 9, 9>& A,
                                          const Eigen::Matrix<double, 9, M>& B,
                                          const Eigen::Matrix<double, 9, 9>& Q,
                                          const Eigen::Matrix<double, M, M>& R,
                                          double dt) const {
        Eigen::Matrix<double, 9, 9> I = Eigen::Matrix<double, 9, 9>::Identity();
        Eigen::Matrix<double, 9, 9> Ad = I + A * dt;
        Eigen::Matrix<double, 9, M> Bd = B * dt;

        Eigen::Matrix<double, 9, 9> Qd = Q * dt;
        Eigen::Matrix<double, M, M> Rd = R * dt;
        Eigen::Matrix<double, 9, 9> P = Qd;

        for (int iter = 0; iter < 3000; iter++) {
            Eigen::Matrix<double, M, M> S = Rd + Bd.transpose() * P * Bd;
            Eigen::Matrix<double, 9, 9> pNext =
                Qd + Ad.transpose() * P * Ad - Ad.transpose() * P * Bd * S.inverse() * Bd.transpose() * P * Ad;

            if ((pNext - P).norm() < 1e-8) {
                P = pNext;
                break;
            }
            P = pNext;
        }

        return (Rd + Bd.transpose() * P * Bd).inverse() * Bd.transpose() * P * Ad;
    }
};
