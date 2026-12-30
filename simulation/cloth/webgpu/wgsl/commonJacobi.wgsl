// 12x12 symmetric Jacobi SPD projection
fn makePDJacobi12(S: ptr<function, array<f32, 144>>) {
    for (var i = 0u; i < 12u; i++) {
        for (var j = i + 1u; j < 12u; j++) {
            let avg = 0.5 * ((*S)[i * 12u + j] + (*S)[j * 12u + i]);
            (*S)[i * 12u + j] = avg;
            (*S)[j * 12u + i] = avg;
        }
    }
    var maxS: f32 = 0.0;
    for (var i = 0u; i < 144u; i++) { maxS = max(maxS, abs((*S)[i])); }
    if (maxS < 1e-16) { return; }

    var V: array<f32, 144>;
    for (var i = 0u; i < 12u; i++) {
        for (var j = 0u; j < 12u; j++) { V[i * 12u + j] = select(0.0, 1.0, i == j); }
    }
    for (var sweep = 0u; sweep < 10u; sweep++) {
        var maxOff: f32 = 0.0;
        for (var p = 0u; p < 11u; p++) {
            for (var q = p + 1u; q < 12u; q++) {
                let apq = (*S)[p * 12u + q];
                maxOff = max(maxOff, abs(apq));
                if (abs(apq) <= maxS * 1e-6) { continue; }
                let app = (*S)[p * 12u + p];
                let aqq = (*S)[q * 12u + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);
                let c = 1.0 / sqrt(1.0 + t * t);
                let s = t * c;
                (*S)[p * 12u + p] = app - t * apq;
                (*S)[q * 12u + q] = aqq + t * apq;
                (*S)[p * 12u + q] = 0.0;
                (*S)[q * 12u + p] = 0.0;
                for (var r = 0u; r < 12u; r++) {
                    if (r != p && r != q) {
                        let arp = (*S)[r * 12u + p];
                        let arq = (*S)[r * 12u + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        (*S)[r * 12u + p] = nrp; (*S)[p * 12u + r] = nrp;
                        (*S)[r * 12u + q] = nrq; (*S)[q * 12u + r] = nrq;
                    }
                    let vrp = V[r * 12u + p];
                    let vrq = V[r * 12u + q];
                    V[r * 12u + p] = c * vrp - s * vrq;
                    V[r * 12u + q] = s * vrp + c * vrq;
                }
            }
        }
        if (maxOff <= maxS * 1e-6) { break; }
    }
    var lam: array<f32, 12>;
    for (var i = 0u; i < 12u; i++) { lam[i] = max((*S)[i * 12u + i], 0.0); }
    for (var i = 0u; i < 12u; i++) {
        for (var j = i; j < 12u; j++) {
            var sum: f32 = 0.0;
            for (var k = 0u; k < 12u; k++) {
                sum += lam[k] * V[i * 12u + k] * V[j * 12u + k];
            }
            (*S)[i * 12u + j] = sum;
            (*S)[j * 12u + i] = sum;
        }
    }
}
