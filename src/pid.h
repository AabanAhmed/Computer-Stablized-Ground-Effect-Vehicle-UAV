/*
Aaban Ahmed
Cascaded PID controller cause regular PID probably won't work since coupling
compare against lqr and smc in the simulation
*/

#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include "types.h"

class pid {
    double dt = 0.01;
    double trimThrottle = 0.337;
    static constexpr double maxDeflection = 0.436; //~25 deg

    double intH = 0.0;
    double intU = 0.0;
    double intPhi = 0.0;

public:
    pid() = default;
    explicit pid(double loopDt, double uTrimThrottle = 0.337)
        : dt(loopDt), trimThrottle(uTrimThrottle) {}

    void reset() {
        intH = 0.0;
        intU = 0.0;
        intPhi = 0.0;
    }

    ControlOutput compute(const Eigen::Matrix<double, 9, 1>& x, const Eigen::Matrix<double, 9, 1>& xGoal) {
        double u = x(0), v = x(1), w = x(2);
        double p = x(3), q = x(4), r = x(5);
        double phi = x(6), theta = x(7), h = x(8);

        double uGoal = xGoal(0);
        double phiGoal = xGoal(6);
        double thetaGoal = xGoal(7);
        double hGoal = xGoal(8);

        //speed PI controls ze Throttle
        double errU = uGoal - u;
        intU = std::clamp(intU + errU * dt, -0.5, 0.5);
        double thr = trimThrottle + 0.40 * errU + 0.15 * intU;

        //outer altitude PID for target pitch
        double errH = hGoal - h;
        intH = std::clamp(intH + errH * dt, -0.15, 0.15);
        double hDot = -w + u * theta;
        double thetaCmd = std::clamp(
            thetaGoal + 0.95 * errH + 0.40 * intH - 0.25 * hDot,
            -0.25, 0.25
        );

        //inner pitch PD for Symmetric Taileron
        double errTheta = thetaCmd - theta;
        double eleSym = 0.65 * errTheta - 0.18 * q;

        //roll PID for differential Taileron (split elevators also control roll)
        double errPhi = phiGoal - phi;
        intPhi = std::clamp(intPhi + errPhi * dt, -0.25, 0.25);
        double ailDiff = 2.80 * errPhi + 0.80 * intPhi - 0.85 * p;

        //dual Rudder damps yaw rate
        double rud = -0.55 * r - 0.80 * errPhi - 0.25 * p;

        ControlOutput out;
        out.throttle = std::clamp(thr, 0.0, 1.0);
        out.tailerons.left = std::clamp(eleSym + ailDiff, -maxDeflection, maxDeflection);
        out.tailerons.right = std::clamp(eleSym - ailDiff, -maxDeflection, maxDeflection);
        out.rudder = std::clamp(rud, -maxDeflection, maxDeflection);
        return out;
    }
};
