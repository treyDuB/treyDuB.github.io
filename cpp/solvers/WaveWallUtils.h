#pragma once

#include <algorithm>
#include <cmath>

namespace sph_wall {

constexpr float kPi = 3.14159265359f;

inline float wallKernelFraction1D(float d, float h) {
    if (d >= h) return 0.0f;
    if (d <= 0.0f) return 0.5f;
    float s = d / h;
    if (s <= 0.5f) {
        float s2 = s * s;
        float s3 = s2 * s;
        float s5 = s3 * s2;
        float s6 = s5 * s;
        return 0.5f - 1.4f * s + (8.0f / 3.0f) * s3 - 4.8f * s5 + 3.2f * s6;
    }
    float t = 1.0f - s;
    float t5 = t * t * t * t * t;
    return 1.6f * t5 - (16.0f / 15.0f) * (t5 * t);
}

inline float computeAnalyticalWallDensity(float px, float py, float pz,
                                          float minX, float maxX,
                                          float by, float bz,
                                          float h, float restDensity) {
    float fx = std::min(1.0f, wallKernelFraction1D(px - minX, h) + wallKernelFraction1D(maxX - px, h));
    float fy = std::min(1.0f, wallKernelFraction1D(py + by, h) + wallKernelFraction1D(by - py, h));
    float fz = std::min(1.0f, wallKernelFraction1D(pz + bz, h) + wallKernelFraction1D(bz - pz, h));
    float wallFrac = 1.0f - (1.0f - fx) * (1.0f - fy) * (1.0f - fz);
    return restDensity * wallFrac;
}

inline float evalWallBarrierAxis(float x, float boundLow, float boundHigh,
                                 float wallDHat, float wallKappa,
                                 float& gradOut, bool computeGrad, bool& outOfBounds) {
    float e = 0.0f;
    float dLow = x - boundLow;
    if (dLow <= 0.0f) {
        outOfBounds = true;
        return 0.0f;
    }
    if (dLow < wallDHat) {
        float u = dLow - wallDHat;
        float logRatio = std::log(dLow / wallDHat);
        e += -wallKappa * u * u * logRatio;
        if (computeGrad) {
            gradOut += -wallKappa * (2.0f * u * logRatio + (u * u) / dLow);
        }
    }

    float dHigh = boundHigh - x;
    if (dHigh <= 0.0f) {
        outOfBounds = true;
        return 0.0f;
    }
    if (dHigh < wallDHat) {
        float u = dHigh - wallDHat;
        float logRatio = std::log(dHigh / wallDHat);
        e += -wallKappa * u * u * logRatio;
        if (computeGrad) {
            gradOut -= -wallKappa * (2.0f * u * logRatio + (u * u) / dHigh);
        }
    }
    return e;
}

inline float evalWallDiagAxis(float x, float boundLow, float boundHigh,
                              float wallDHat, float wallKappa) {
    float d = 0.0f;
    float dLow = x - boundLow;
    if (dLow > 0.0f && dLow < wallDHat) {
        float u = wallDHat - dLow;
        d += wallKappa * (-2.0f * std::log(dLow / wallDHat) + (u * (wallDHat + 3.0f * dLow)) / (dLow * dLow));
    }
    float dHigh = boundHigh - x;
    if (dHigh > 0.0f && dHigh < wallDHat) {
        float u = wallDHat - dHigh;
        d += wallKappa * (-2.0f * std::log(dHigh / wallDHat) + (u * (wallDHat + 3.0f * dHigh)) / (dHigh * dHigh));
    }
    return d;
}

inline void checkWallStepAsym(float pos, float boundLow, float boundHigh, float pk, float& alphaMax) {
    if (pk < 0.0f) {
        float dLow = pos - boundLow;
        if (dLow + pk <= 0.1f * dLow) {
            alphaMax = std::min(alphaMax, 0.9f * dLow / (-pk));
        }
    } else if (pk > 0.0f) {
        float dHigh = boundHigh - pos;
        if (dHigh - pk <= 0.1f * dHigh) {
            alphaMax = std::min(alphaMax, 0.9f * dHigh / pk);
        }
    }
}

struct WaveWallState {
    bool enabled = false;
    float frequency = 1.0f;     // Hz
    float distance = 0.40f;     // Peak-to-peak travel distance around boundsHalfX
    float phase = 0.0f;         // Current phase in [0, 2*pi)
    float rightBoundX = 0.5f;   // Current right wall coordinate
    float rightWallVelX = 0.0f; // Current right wall velocity

    void reset(float boundsHalfX) {
        phase = 0.0f;
        rightBoundX = boundsHalfX;
        rightWallVelX = 0.0f;
    }

    void setParams(bool inEnabled, float inFrequency, float inDistance) {
        enabled = inEnabled;
        frequency = std::clamp(inFrequency, 0.05f, 5.0f);
        distance = std::clamp(inDistance, 0.0f, 0.60f);
    }

    float getVolumeMaxX(float boundsHalfX) const {
        if (enabled || phase > 0.0f) {
            return boundsHalfX + 0.5f * distance;
        }
        return std::max(boundsHalfX, rightBoundX);
    }

    void advance(float dt, float boundsHalfX) {
        const float halfAmp = 0.5f * distance;
        if (enabled) {
            if (halfAmp <= 1e-6f || frequency <= 0.0f) {
                rightWallVelX = 0.0f;
                rightBoundX = boundsHalfX;
                return;
            }
            phase = std::fmod(phase + 2.0f * kPi * frequency * dt, 2.0f * kPi);
            float nextRightX = boundsHalfX + halfAmp * std::sin(phase);
            rightWallVelX = (dt > 0.0f) ? (nextRightX - rightBoundX) / dt : 0.0f;
            rightBoundX = nextRightX;
            return;
        }

        // Disabled mid-cycle: finish smooth half-wave to next 0.5 crossing (pi or 2*pi) and stop
        if (phase <= 0.0f) {
            rightBoundX = boundsHalfX;
            rightWallVelX = 0.0f;
            return;
        }

        float targetPhase = (phase < kPi) ? kPi : (2.0f * kPi);
        float retFreq = std::max(frequency, 0.25f);
        float nextPhase = phase + 2.0f * kPi * retFreq * dt;
        if (nextPhase >= targetPhase) {
            phase = 0.0f;
            rightWallVelX = (dt > 0.0f) ? (boundsHalfX - rightBoundX) / dt : 0.0f;
            rightBoundX = boundsHalfX;
        } else {
            phase = nextPhase;
            float nextRightX = boundsHalfX + halfAmp * std::sin(phase);
            rightWallVelX = (dt > 0.0f) ? (nextRightX - rightBoundX) / dt : 0.0f;
            rightBoundX = nextRightX;
        }
    }
};

} // namespace sph_wall
