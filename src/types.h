#pragma once

struct TaileronPair {
    double left = 0.0;
    double right = 0.0;
};

struct ControlOutput {
    double throttle = 0.0;
    TaileronPair tailerons;
    double rudder = 0.0;
};