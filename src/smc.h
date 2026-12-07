/*
Aaban Ahmed
SMC controller to compare controllers against a nonlinear method, probably going to chatter cause no bounds
*/

#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include "types.h"

class smc {
    double U0 = 15.0;
    double trimThrottle = 0.337;
    static constexpr double maxDeflection = 0.436; //~25 deg

    static constexpr double Xu = -0.2199;
    static constexpr double Lv = -1.5244; //unused
    static constexpr double Lp = -3.7568; //unused
    static constexpr double Mw = -38.7394;
    static constexpr double Mq = -3.6363;
    static constexpr double Nv = 1.1185; //unused
    static constexpr double Nr = -1.1905; //unused

    static constexpr double X_thr = 4.8907;
    static constexpr double L_ail = 2.1885; //unused
    static constexpr double M_ele = 35.156;
    static constexpr double N_rud = 9.4572; //unused

public:
    smc() = default;
    explicit smc(double cruiseSpeed, double uTrimThrottle = 0.337)
        : U0(cruiseSpeed), trimThrottle(uTrimThrottle) {}

    ControlOutput compute(const Eigen::Matrix<double, 9, 1>& x, const Eigen::Matrix<double, 9, 1>& xGoal) const {
        double u = x(0), v = x(1), w = x(2);
        double p = x(3), q = x(4), r = x(5);
        double phi = x(6), theta = x(7), h = x(8);

        double uGoal = xGoal(0);
        double phiGoal = xGoal(6);
        double thetaGoal = xGoal(7);
        double hGoal = xGoal(8);

        //speed sliding surface for throttle
        double sU = u - uGoal;
        double uEqThr = -(Xu * (u - U0) - 9.81 * theta) / X_thr;
        double thr = trimThrottle + uEqThr - 0.45 * std::tanh(sU / 0.6);

        //coupled altitude + pitch sliding surface for symmetric taileron (elevators)
        double errH = h - hGoal;
        double hDot = -w + U0 * theta;
        double thetaDes = std::clamp(thetaGoal - 0.95 * errH - 0.28 * hDot, -0.25, 0.25);

        constexpr double lambdaTheta = 6.5;
        double sTheta = q + lambdaTheta * (theta - thetaDes);
        double uEqEle = -(Mw * w + Mq * q) / (2.0 * M_ele);
        double eleSym = uEqEle - 0.20 * std::tanh(sTheta / 0.20);

        //roll sliding surface for differential taileron (elevators act as ailerons)
        constexpr double lambdaPhi = 2.0;
        double sPhi = p + lambdaPhi * (phi - phiGoal);
        double ailDiff = -0.08 * std::tanh(sPhi / 0.35);

        //yaw + roll-coupled sliding surface for rudder
        double sR = r + 0.6 * v + 1.4 * (phi - phiGoal) + 0.3 * p;
        double rud = -0.16 * std::tanh(sR / 0.25);

        ControlOutput out;
        out.throttle = std::clamp(thr, 0.0, 1.0);
        out.tailerons.left = std::clamp(eleSym + ailDiff, -maxDeflection, maxDeflection);
        out.tailerons.right = std::clamp(eleSym - ailDiff, -maxDeflection, maxDeflection);
        out.rudder = std::clamp(rud, -maxDeflection, maxDeflection);
        return out;
    }
};
