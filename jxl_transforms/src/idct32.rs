// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![allow(unused)]
#![allow(clippy::type_complexity)]
#![allow(clippy::erasing_op)]
#![allow(clippy::identity_op)]
use jxl_simd::{F32SimdVec, FixedStridedF32Mut, SimdDescriptor};

use crate::*;

#[allow(clippy::too_many_arguments)]
#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn idct_32<D: SimdDescriptor>(
    d: D,
    mut v0: D::F32Vec,
    mut v1: D::F32Vec,
    mut v2: D::F32Vec,
    mut v3: D::F32Vec,
    mut v4: D::F32Vec,
    mut v5: D::F32Vec,
    mut v6: D::F32Vec,
    mut v7: D::F32Vec,
    mut v8: D::F32Vec,
    mut v9: D::F32Vec,
    mut v10: D::F32Vec,
    mut v11: D::F32Vec,
    mut v12: D::F32Vec,
    mut v13: D::F32Vec,
    mut v14: D::F32Vec,
    mut v15: D::F32Vec,
    mut v16: D::F32Vec,
    mut v17: D::F32Vec,
    mut v18: D::F32Vec,
    mut v19: D::F32Vec,
    mut v20: D::F32Vec,
    mut v21: D::F32Vec,
    mut v22: D::F32Vec,
    mut v23: D::F32Vec,
    mut v24: D::F32Vec,
    mut v25: D::F32Vec,
    mut v26: D::F32Vec,
    mut v27: D::F32Vec,
    mut v28: D::F32Vec,
    mut v29: D::F32Vec,
    mut v30: D::F32Vec,
    mut v31: D::F32Vec,
) -> (
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
) {
    let mut v32 = v0 + v16;
    let mut v33 = v0 - v16;
    let mut v34 = v8 + v24;
    let mut v35 = v8 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v36 = v35 + v34;
    let mut v37 = v35 - v34;
    let mul = D::F32Vec::splat(d, 0.5411961001461970);
    let mut v38 = v36.mul_add(mul, v32);
    let mut v39 = v36.neg_mul_add(mul, v32);
    let mul = D::F32Vec::splat(d, 1.3065629648763764);
    let mut v40 = v37.mul_add(mul, v33);
    let mut v41 = v37.neg_mul_add(mul, v33);
    let mut v42 = v4 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v43 = v28 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v44 = v12 + v20;
    let mut v45 = v12 - v20;
    let mut v46 = v42 + v44;
    let mut v47 = v42 - v44;
    let mut v48 = v43 + v45;
    let mut v49 = v43 - v45;
    let t = D::F32Vec::splat(d, 0.1989123673796580);
    let c = D::F32Vec::splat(d, 0.9807852804032304);
    let mut v50 = v48.mul_add(t, v46);
    let mut v51 = v46.neg_mul_add(t, v48);
    let mut v52 = v50.mul_add(c, v38);
    let mut v53 = v50.neg_mul_add(c, v38);
    let mut v54 = v51.neg_mul_add(c, v39);
    let mut v55 = v51.mul_add(c, v39);
    let t = D::F32Vec::splat(d, 0.6681786379192989);
    let c = D::F32Vec::splat(d, 0.8314696123025452);
    let mut v56 = v49.neg_mul_add(t, v47);
    let mut v57 = v47.mul_add(t, v49);
    let mut v58 = v56.mul_add(c, v40);
    let mut v59 = v56.neg_mul_add(c, v40);
    let mut v60 = v57.mul_add(c, v41);
    let mut v61 = v57.neg_mul_add(c, v41);
    let mut v62 = v2 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v63 = v30 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v64 = v6 + v10;
    let mut v65 = v6 - v10;
    let mut v66 = v14 + v18;
    let mut v67 = v14 - v18;
    let mut v68 = v22 + v26;
    let mut v69 = v22 - v26;
    let mut v70 = v62 + v66;
    let mut v71 = v62 - v66;
    let mut v72 = v64 + v68;
    let mut v73 = v64 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v74 = v73 + v72;
    let mut v75 = v73 - v72;
    let mul = D::F32Vec::splat(d, 0.5411961001461970);
    let mut v76 = v74.mul_add(mul, v70);
    let mut v77 = v74.neg_mul_add(mul, v70);
    let mul = D::F32Vec::splat(d, 1.3065629648763764);
    let mut v78 = v75.mul_add(mul, v71);
    let mut v79 = v75.neg_mul_add(mul, v71);
    let mut v80 = v63 + v67;
    let mut v81 = v63 - v67;
    let mut v82 = v69 + v65;
    let mut v83 = v69 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v84 = v83 + v82;
    let mut v85 = v83 - v82;
    let mul = D::F32Vec::splat(d, 0.5411961001461970);
    let mut v86 = v84.mul_add(mul, v80);
    let mut v87 = v84.neg_mul_add(mul, v80);
    let mul = D::F32Vec::splat(d, 1.3065629648763764);
    let mut v88 = v85.mul_add(mul, v81);
    let mut v89 = v85.neg_mul_add(mul, v81);
    let t = D::F32Vec::splat(d, 0.0984914033571642);
    let c = D::F32Vec::splat(d, 0.9951847266721969);
    let mut v90 = v86.mul_add(t, v76);
    let mut v91 = v76.neg_mul_add(t, v86);
    let mut v92 = v90.mul_add(c, v52);
    let mut v93 = v90.neg_mul_add(c, v52);
    let mut v94 = v91.neg_mul_add(c, v53);
    let mut v95 = v91.mul_add(c, v53);
    let t = D::F32Vec::splat(d, 0.3033466836073424);
    let c = D::F32Vec::splat(d, 0.9569403357322088);
    let mut v96 = v88.neg_mul_add(t, v78);
    let mut v97 = v78.mul_add(t, v88);
    let mut v98 = v96.mul_add(c, v58);
    let mut v99 = v96.neg_mul_add(c, v58);
    let mut v100 = v97.mul_add(c, v59);
    let mut v101 = v97.neg_mul_add(c, v59);
    let t = D::F32Vec::splat(d, 0.5345111359507916);
    let c = D::F32Vec::splat(d, 0.8819212643483550);
    let mut v102 = v89.mul_add(t, v79);
    let mut v103 = v79.neg_mul_add(t, v89);
    let mut v104 = v102.mul_add(c, v60);
    let mut v105 = v102.neg_mul_add(c, v60);
    let mut v106 = v103.neg_mul_add(c, v61);
    let mut v107 = v103.mul_add(c, v61);
    let t = D::F32Vec::splat(d, 0.8206787908286602);
    let c = D::F32Vec::splat(d, 0.7730104533627370);
    let mut v108 = v87.neg_mul_add(t, v77);
    let mut v109 = v77.mul_add(t, v87);
    let mut v110 = v108.mul_add(c, v54);
    let mut v111 = v108.neg_mul_add(c, v54);
    let mut v112 = v109.mul_add(c, v55);
    let mut v113 = v109.neg_mul_add(c, v55);
    let mut v114 = v1 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v115 = v31 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v116 = v3 + v5;
    let mut v117 = v3 - v5;
    let mut v118 = v7 + v9;
    let mut v119 = v7 - v9;
    let mut v120 = v11 + v13;
    let mut v121 = v11 - v13;
    let mut v122 = v15 + v17;
    let mut v123 = v15 - v17;
    let mut v124 = v19 + v21;
    let mut v125 = v19 - v21;
    let mut v126 = v23 + v25;
    let mut v127 = v23 - v25;
    let mut v128 = v27 + v29;
    let mut v129 = v27 - v29;
    let mut v130 = v114 + v122;
    let mut v131 = v114 - v122;
    let mut v132 = v118 + v126;
    let mut v133 = v118 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v134 = v133 + v132;
    let mut v135 = v133 - v132;
    let mul = D::F32Vec::splat(d, 0.5411961001461970);
    let mut v136 = v134.mul_add(mul, v130);
    let mut v137 = v134.neg_mul_add(mul, v130);
    let mul = D::F32Vec::splat(d, 1.3065629648763764);
    let mut v138 = v135.mul_add(mul, v131);
    let mut v139 = v135.neg_mul_add(mul, v131);
    let mut v140 = v116 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v141 = v128 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v142 = v120 + v124;
    let mut v143 = v120 - v124;
    let mut v144 = v140 + v142;
    let mut v145 = v140 - v142;
    let mut v146 = v141 + v143;
    let mut v147 = v141 - v143;
    let t = D::F32Vec::splat(d, 0.1989123673796580);
    let c = D::F32Vec::splat(d, 0.9807852804032304);
    let mut v148 = v146.mul_add(t, v144);
    let mut v149 = v144.neg_mul_add(t, v146);
    let mut v150 = v148.mul_add(c, v136);
    let mut v151 = v148.neg_mul_add(c, v136);
    let mut v152 = v149.neg_mul_add(c, v137);
    let mut v153 = v149.mul_add(c, v137);
    let t = D::F32Vec::splat(d, 0.6681786379192989);
    let c = D::F32Vec::splat(d, 0.8314696123025452);
    let mut v154 = v147.neg_mul_add(t, v145);
    let mut v155 = v145.mul_add(t, v147);
    let mut v156 = v154.mul_add(c, v138);
    let mut v157 = v154.neg_mul_add(c, v138);
    let mut v158 = v155.mul_add(c, v139);
    let mut v159 = v155.neg_mul_add(c, v139);
    let mut v160 = v115 + v123;
    let mut v161 = v115 - v123;
    let mut v162 = v127 + v119;
    let mut v163 = v127 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v164 = v163 + v162;
    let mut v165 = v163 - v162;
    let mul = D::F32Vec::splat(d, 0.5411961001461970);
    let mut v166 = v164.mul_add(mul, v160);
    let mut v167 = v164.neg_mul_add(mul, v160);
    let mul = D::F32Vec::splat(d, 1.3065629648763764);
    let mut v168 = v165.mul_add(mul, v161);
    let mut v169 = v165.neg_mul_add(mul, v161);
    let mut v170 = v129 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v171 = v117 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v172 = v125 + v121;
    let mut v173 = v125 - v121;
    let mut v174 = v170 + v172;
    let mut v175 = v170 - v172;
    let mut v176 = v171 + v173;
    let mut v177 = v171 - v173;
    let t = D::F32Vec::splat(d, 0.1989123673796580);
    let c = D::F32Vec::splat(d, 0.9807852804032304);
    let mut v178 = v176.mul_add(t, v174);
    let mut v179 = v174.neg_mul_add(t, v176);
    let mut v180 = v178.mul_add(c, v166);
    let mut v181 = v178.neg_mul_add(c, v166);
    let mut v182 = v179.neg_mul_add(c, v167);
    let mut v183 = v179.mul_add(c, v167);
    let t = D::F32Vec::splat(d, 0.6681786379192989);
    let c = D::F32Vec::splat(d, 0.8314696123025452);
    let mut v184 = v177.neg_mul_add(t, v175);
    let mut v185 = v175.mul_add(t, v177);
    let mut v186 = v184.mul_add(c, v168);
    let mut v187 = v184.neg_mul_add(c, v168);
    let mut v188 = v185.mul_add(c, v169);
    let mut v189 = v185.neg_mul_add(c, v169);
    let t = D::F32Vec::splat(d, 0.0491268497694673);
    let c = D::F32Vec::splat(d, 0.9987954562051724);
    let mut v190 = v180.mul_add(t, v150);
    let mut v191 = v150.neg_mul_add(t, v180);
    let mut v192 = v190.mul_add(c, v92);
    let mut v193 = v190.neg_mul_add(c, v92);
    let mut v194 = v191.neg_mul_add(c, v93);
    let mut v195 = v191.mul_add(c, v93);
    let t = D::F32Vec::splat(d, 0.1483359875383474);
    let c = D::F32Vec::splat(d, 0.9891765099647810);
    let mut v196 = v186.neg_mul_add(t, v156);
    let mut v197 = v156.mul_add(t, v186);
    let mut v198 = v196.mul_add(c, v98);
    let mut v199 = v196.neg_mul_add(c, v98);
    let mut v200 = v197.mul_add(c, v99);
    let mut v201 = v197.neg_mul_add(c, v99);
    let t = D::F32Vec::splat(d, 0.2504869601913055);
    let c = D::F32Vec::splat(d, 0.9700312531945440);
    let mut v202 = v188.mul_add(t, v158);
    let mut v203 = v158.neg_mul_add(t, v188);
    let mut v204 = v202.mul_add(c, v104);
    let mut v205 = v202.neg_mul_add(c, v104);
    let mut v206 = v203.neg_mul_add(c, v105);
    let mut v207 = v203.mul_add(c, v105);
    let t = D::F32Vec::splat(d, 0.3578057213145241);
    let c = D::F32Vec::splat(d, 0.9415440651830208);
    let mut v208 = v182.neg_mul_add(t, v152);
    let mut v209 = v152.mul_add(t, v182);
    let mut v210 = v208.mul_add(c, v110);
    let mut v211 = v208.neg_mul_add(c, v110);
    let mut v212 = v209.mul_add(c, v111);
    let mut v213 = v209.neg_mul_add(c, v111);
    let t = D::F32Vec::splat(d, 0.4729647758913199);
    let c = D::F32Vec::splat(d, 0.9039892931234433);
    let mut v214 = v183.mul_add(t, v153);
    let mut v215 = v153.neg_mul_add(t, v183);
    let mut v216 = v214.mul_add(c, v112);
    let mut v217 = v214.neg_mul_add(c, v112);
    let mut v218 = v215.neg_mul_add(c, v113);
    let mut v219 = v215.mul_add(c, v113);
    let t = D::F32Vec::splat(d, 0.5993769336819237);
    let c = D::F32Vec::splat(d, 0.8577286100002721);
    let mut v220 = v189.neg_mul_add(t, v159);
    let mut v221 = v159.mul_add(t, v189);
    let mut v222 = v220.mul_add(c, v106);
    let mut v223 = v220.neg_mul_add(c, v106);
    let mut v224 = v221.mul_add(c, v107);
    let mut v225 = v221.neg_mul_add(c, v107);
    let t = D::F32Vec::splat(d, 0.7416505462720354);
    let c = D::F32Vec::splat(d, 0.8032075314806449);
    let mut v226 = v187.mul_add(t, v157);
    let mut v227 = v157.neg_mul_add(t, v187);
    let mut v228 = v226.mul_add(c, v100);
    let mut v229 = v226.neg_mul_add(c, v100);
    let mut v230 = v227.neg_mul_add(c, v101);
    let mut v231 = v227.mul_add(c, v101);
    let t = D::F32Vec::splat(d, 0.9063471690191470);
    let c = D::F32Vec::splat(d, 0.7409511253549591);
    let mut v232 = v181.neg_mul_add(t, v151);
    let mut v233 = v151.mul_add(t, v181);
    let mut v234 = v232.mul_add(c, v94);
    let mut v235 = v232.neg_mul_add(c, v94);
    let mut v236 = v233.mul_add(c, v95);
    let mut v237 = v233.neg_mul_add(c, v95);
    (
        v192, v198, v204, v210, v216, v222, v228, v234, v236, v230, v224, v218, v212, v206, v200,
        v194, v195, v201, v207, v213, v219, v225, v231, v237, v235, v229, v223, v217, v211, v205,
        v199, v193,
    )
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn idct_32_array<D: SimdDescriptor>(d: D, data: &mut [D::F32Vec; 32]) {
    let (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15) = idct_16(
        d, data[0], data[2], data[4], data[6], data[8], data[10], data[12], data[14], data[16],
        data[18], data[20], data[22], data[24], data[26], data[28], data[30],
    );
    let sqrt2 = D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let u0 = data[1] * sqrt2;
    let v0 = data[31] * sqrt2;
    let a = data[3];
    let b = data[5];
    let u1 = a + b;
    let v7 = a - b;
    let a = data[7];
    let b = data[9];
    let u2 = a + b;
    let v6 = a - b;
    let a = data[11];
    let b = data[13];
    let u3 = a + b;
    let v5 = a - b;
    let a = data[15];
    let b = data[17];
    let u4 = a + b;
    let v4 = a - b;
    let a = data[19];
    let b = data[21];
    let u5 = a + b;
    let v3 = a - b;
    let a = data[23];
    let b = data[25];
    let u6 = a + b;
    let v2 = a - b;
    let a = data[27];
    let b = data[29];
    let u7 = a + b;
    let v1 = a - b;
    let (u0, u1, u2, u3, u4, u5, u6, u7) = idct_8(d, u0, u1, u2, u3, u4, u5, u6, u7);
    let (v0, v1, v2, v3, v4, v5, v6, v7) = idct_8(d, v0, v1, v2, v3, v4, v5, v6, v7);
    let t = D::F32Vec::splat(d, 0.0491268497694673);
    let c = D::F32Vec::splat(d, 0.9987954562051724);
    let p = v0.mul_add(t, u0);
    let q = u0.neg_mul_add(t, v0);
    data[0] = p.mul_add(c, e0);
    data[31] = p.neg_mul_add(c, e0);
    data[15] = q.neg_mul_add(c, e15);
    data[16] = q.mul_add(c, e15);
    let t = D::F32Vec::splat(d, 0.1483359875383474);
    let c = D::F32Vec::splat(d, 0.9891765099647810);
    let p = v1.neg_mul_add(t, u1);
    let q = u1.mul_add(t, v1);
    data[1] = p.mul_add(c, e1);
    data[30] = p.neg_mul_add(c, e1);
    data[14] = q.mul_add(c, e14);
    data[17] = q.neg_mul_add(c, e14);
    let t = D::F32Vec::splat(d, 0.2504869601913055);
    let c = D::F32Vec::splat(d, 0.9700312531945440);
    let p = v2.mul_add(t, u2);
    let q = u2.neg_mul_add(t, v2);
    data[2] = p.mul_add(c, e2);
    data[29] = p.neg_mul_add(c, e2);
    data[13] = q.neg_mul_add(c, e13);
    data[18] = q.mul_add(c, e13);
    let t = D::F32Vec::splat(d, 0.3578057213145241);
    let c = D::F32Vec::splat(d, 0.9415440651830208);
    let p = v3.neg_mul_add(t, u3);
    let q = u3.mul_add(t, v3);
    data[3] = p.mul_add(c, e3);
    data[28] = p.neg_mul_add(c, e3);
    data[12] = q.mul_add(c, e12);
    data[19] = q.neg_mul_add(c, e12);
    let t = D::F32Vec::splat(d, 0.4729647758913199);
    let c = D::F32Vec::splat(d, 0.9039892931234433);
    let p = v4.mul_add(t, u4);
    let q = u4.neg_mul_add(t, v4);
    data[4] = p.mul_add(c, e4);
    data[27] = p.neg_mul_add(c, e4);
    data[11] = q.neg_mul_add(c, e11);
    data[20] = q.mul_add(c, e11);
    let t = D::F32Vec::splat(d, 0.5993769336819237);
    let c = D::F32Vec::splat(d, 0.8577286100002721);
    let p = v5.neg_mul_add(t, u5);
    let q = u5.mul_add(t, v5);
    data[5] = p.mul_add(c, e5);
    data[26] = p.neg_mul_add(c, e5);
    data[10] = q.mul_add(c, e10);
    data[21] = q.neg_mul_add(c, e10);
    let t = D::F32Vec::splat(d, 0.7416505462720354);
    let c = D::F32Vec::splat(d, 0.8032075314806449);
    let p = v6.mul_add(t, u6);
    let q = u6.neg_mul_add(t, v6);
    data[6] = p.mul_add(c, e6);
    data[25] = p.neg_mul_add(c, e6);
    data[9] = q.neg_mul_add(c, e9);
    data[22] = q.mul_add(c, e9);
    let t = D::F32Vec::splat(d, 0.9063471690191470);
    let c = D::F32Vec::splat(d, 0.7409511253549591);
    let p = v7.neg_mul_add(t, u7);
    let q = u7.mul_add(t, v7);
    data[7] = p.mul_add(c, e7);
    data[24] = p.neg_mul_add(c, e7);
    data[8] = q.mul_add(c, e8);
    data[23] = q.neg_mul_add(c, e8);
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
) {
    assert!(data.len() > 31 * stride);
    let (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15) = idct_16(
        d,
        D::F32Vec::load_array(d, &data[0 * stride]),
        D::F32Vec::load_array(d, &data[2 * stride]),
        D::F32Vec::load_array(d, &data[4 * stride]),
        D::F32Vec::load_array(d, &data[6 * stride]),
        D::F32Vec::load_array(d, &data[8 * stride]),
        D::F32Vec::load_array(d, &data[10 * stride]),
        D::F32Vec::load_array(d, &data[12 * stride]),
        D::F32Vec::load_array(d, &data[14 * stride]),
        D::F32Vec::load_array(d, &data[16 * stride]),
        D::F32Vec::load_array(d, &data[18 * stride]),
        D::F32Vec::load_array(d, &data[20 * stride]),
        D::F32Vec::load_array(d, &data[22 * stride]),
        D::F32Vec::load_array(d, &data[24 * stride]),
        D::F32Vec::load_array(d, &data[26 * stride]),
        D::F32Vec::load_array(d, &data[28 * stride]),
        D::F32Vec::load_array(d, &data[30 * stride]),
    );
    let sqrt2 = D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let u0 = D::F32Vec::load_array(d, &data[1 * stride]) * sqrt2;
    let v0 = D::F32Vec::load_array(d, &data[31 * stride]) * sqrt2;
    let a = D::F32Vec::load_array(d, &data[3 * stride]);
    let b = D::F32Vec::load_array(d, &data[5 * stride]);
    let u1 = a + b;
    let v7 = a - b;
    let a = D::F32Vec::load_array(d, &data[7 * stride]);
    let b = D::F32Vec::load_array(d, &data[9 * stride]);
    let u2 = a + b;
    let v6 = a - b;
    let a = D::F32Vec::load_array(d, &data[11 * stride]);
    let b = D::F32Vec::load_array(d, &data[13 * stride]);
    let u3 = a + b;
    let v5 = a - b;
    let a = D::F32Vec::load_array(d, &data[15 * stride]);
    let b = D::F32Vec::load_array(d, &data[17 * stride]);
    let u4 = a + b;
    let v4 = a - b;
    let a = D::F32Vec::load_array(d, &data[19 * stride]);
    let b = D::F32Vec::load_array(d, &data[21 * stride]);
    let u5 = a + b;
    let v3 = a - b;
    let a = D::F32Vec::load_array(d, &data[23 * stride]);
    let b = D::F32Vec::load_array(d, &data[25 * stride]);
    let u6 = a + b;
    let v2 = a - b;
    let a = D::F32Vec::load_array(d, &data[27 * stride]);
    let b = D::F32Vec::load_array(d, &data[29 * stride]);
    let u7 = a + b;
    let v1 = a - b;
    let (u0, u1, u2, u3, u4, u5, u6, u7) = idct_8(d, u0, u1, u2, u3, u4, u5, u6, u7);
    let (v0, v1, v2, v3, v4, v5, v6, v7) = idct_8(d, v0, v1, v2, v3, v4, v5, v6, v7);
    let t = D::F32Vec::splat(d, 0.0491268497694673);
    let c = D::F32Vec::splat(d, 0.9987954562051724);
    let p = v0.mul_add(t, u0);
    let q = u0.neg_mul_add(t, v0);
    (p.mul_add(c, e0)).store_array(&mut data[0 * stride]);
    (p.neg_mul_add(c, e0)).store_array(&mut data[31 * stride]);
    (q.neg_mul_add(c, e15)).store_array(&mut data[15 * stride]);
    (q.mul_add(c, e15)).store_array(&mut data[16 * stride]);
    let t = D::F32Vec::splat(d, 0.1483359875383474);
    let c = D::F32Vec::splat(d, 0.9891765099647810);
    let p = v1.neg_mul_add(t, u1);
    let q = u1.mul_add(t, v1);
    (p.mul_add(c, e1)).store_array(&mut data[1 * stride]);
    (p.neg_mul_add(c, e1)).store_array(&mut data[30 * stride]);
    (q.mul_add(c, e14)).store_array(&mut data[14 * stride]);
    (q.neg_mul_add(c, e14)).store_array(&mut data[17 * stride]);
    let t = D::F32Vec::splat(d, 0.2504869601913055);
    let c = D::F32Vec::splat(d, 0.9700312531945440);
    let p = v2.mul_add(t, u2);
    let q = u2.neg_mul_add(t, v2);
    (p.mul_add(c, e2)).store_array(&mut data[2 * stride]);
    (p.neg_mul_add(c, e2)).store_array(&mut data[29 * stride]);
    (q.neg_mul_add(c, e13)).store_array(&mut data[13 * stride]);
    (q.mul_add(c, e13)).store_array(&mut data[18 * stride]);
    let t = D::F32Vec::splat(d, 0.3578057213145241);
    let c = D::F32Vec::splat(d, 0.9415440651830208);
    let p = v3.neg_mul_add(t, u3);
    let q = u3.mul_add(t, v3);
    (p.mul_add(c, e3)).store_array(&mut data[3 * stride]);
    (p.neg_mul_add(c, e3)).store_array(&mut data[28 * stride]);
    (q.mul_add(c, e12)).store_array(&mut data[12 * stride]);
    (q.neg_mul_add(c, e12)).store_array(&mut data[19 * stride]);
    let t = D::F32Vec::splat(d, 0.4729647758913199);
    let c = D::F32Vec::splat(d, 0.9039892931234433);
    let p = v4.mul_add(t, u4);
    let q = u4.neg_mul_add(t, v4);
    (p.mul_add(c, e4)).store_array(&mut data[4 * stride]);
    (p.neg_mul_add(c, e4)).store_array(&mut data[27 * stride]);
    (q.neg_mul_add(c, e11)).store_array(&mut data[11 * stride]);
    (q.mul_add(c, e11)).store_array(&mut data[20 * stride]);
    let t = D::F32Vec::splat(d, 0.5993769336819237);
    let c = D::F32Vec::splat(d, 0.8577286100002721);
    let p = v5.neg_mul_add(t, u5);
    let q = u5.mul_add(t, v5);
    (p.mul_add(c, e5)).store_array(&mut data[5 * stride]);
    (p.neg_mul_add(c, e5)).store_array(&mut data[26 * stride]);
    (q.mul_add(c, e10)).store_array(&mut data[10 * stride]);
    (q.neg_mul_add(c, e10)).store_array(&mut data[21 * stride]);
    let t = D::F32Vec::splat(d, 0.7416505462720354);
    let c = D::F32Vec::splat(d, 0.8032075314806449);
    let p = v6.mul_add(t, u6);
    let q = u6.neg_mul_add(t, v6);
    (p.mul_add(c, e6)).store_array(&mut data[6 * stride]);
    (p.neg_mul_add(c, e6)).store_array(&mut data[25 * stride]);
    (q.neg_mul_add(c, e9)).store_array(&mut data[9 * stride]);
    (q.mul_add(c, e9)).store_array(&mut data[22 * stride]);
    let t = D::F32Vec::splat(d, 0.9063471690191470);
    let c = D::F32Vec::splat(d, 0.7409511253549591);
    let p = v7.neg_mul_add(t, u7);
    let q = u7.mul_add(t, v7);
    (p.mul_add(c, e7)).store_array(&mut data[7 * stride]);
    (p.neg_mul_add(c, e7)).store_array(&mut data[24 * stride]);
    (q.mul_add(c, e8)).store_array(&mut data[8 * stride]);
    (q.neg_mul_add(c, e8)).store_array(&mut data[23 * stride]);
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32_to_out<D: SimdDescriptor>(
    d: D,
    data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    assert!(data.len() > 31 * stride);
    let mut out = FixedStridedF32Mut::<D, 32>::new(out, out_stride);
    let (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15) = idct_16(
        d,
        D::F32Vec::load_array(d, &data[0 * stride]),
        D::F32Vec::load_array(d, &data[2 * stride]),
        D::F32Vec::load_array(d, &data[4 * stride]),
        D::F32Vec::load_array(d, &data[6 * stride]),
        D::F32Vec::load_array(d, &data[8 * stride]),
        D::F32Vec::load_array(d, &data[10 * stride]),
        D::F32Vec::load_array(d, &data[12 * stride]),
        D::F32Vec::load_array(d, &data[14 * stride]),
        D::F32Vec::load_array(d, &data[16 * stride]),
        D::F32Vec::load_array(d, &data[18 * stride]),
        D::F32Vec::load_array(d, &data[20 * stride]),
        D::F32Vec::load_array(d, &data[22 * stride]),
        D::F32Vec::load_array(d, &data[24 * stride]),
        D::F32Vec::load_array(d, &data[26 * stride]),
        D::F32Vec::load_array(d, &data[28 * stride]),
        D::F32Vec::load_array(d, &data[30 * stride]),
    );
    let sqrt2 = D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let u0 = D::F32Vec::load_array(d, &data[1 * stride]) * sqrt2;
    let v0 = D::F32Vec::load_array(d, &data[31 * stride]) * sqrt2;
    let a = D::F32Vec::load_array(d, &data[3 * stride]);
    let b = D::F32Vec::load_array(d, &data[5 * stride]);
    let u1 = a + b;
    let v7 = a - b;
    let a = D::F32Vec::load_array(d, &data[7 * stride]);
    let b = D::F32Vec::load_array(d, &data[9 * stride]);
    let u2 = a + b;
    let v6 = a - b;
    let a = D::F32Vec::load_array(d, &data[11 * stride]);
    let b = D::F32Vec::load_array(d, &data[13 * stride]);
    let u3 = a + b;
    let v5 = a - b;
    let a = D::F32Vec::load_array(d, &data[15 * stride]);
    let b = D::F32Vec::load_array(d, &data[17 * stride]);
    let u4 = a + b;
    let v4 = a - b;
    let a = D::F32Vec::load_array(d, &data[19 * stride]);
    let b = D::F32Vec::load_array(d, &data[21 * stride]);
    let u5 = a + b;
    let v3 = a - b;
    let a = D::F32Vec::load_array(d, &data[23 * stride]);
    let b = D::F32Vec::load_array(d, &data[25 * stride]);
    let u6 = a + b;
    let v2 = a - b;
    let a = D::F32Vec::load_array(d, &data[27 * stride]);
    let b = D::F32Vec::load_array(d, &data[29 * stride]);
    let u7 = a + b;
    let v1 = a - b;
    let (u0, u1, u2, u3, u4, u5, u6, u7) = idct_8(d, u0, u1, u2, u3, u4, u5, u6, u7);
    let (v0, v1, v2, v3, v4, v5, v6, v7) = idct_8(d, v0, v1, v2, v3, v4, v5, v6, v7);
    let t = D::F32Vec::splat(d, 0.0491268497694673);
    let c = D::F32Vec::splat(d, 0.9987954562051724);
    let p = v0.mul_add(t, u0);
    let q = u0.neg_mul_add(t, v0);
    out.store_row::<0>(p.mul_add(c, e0));
    out.store_row::<31>(p.neg_mul_add(c, e0));
    out.store_row::<15>(q.neg_mul_add(c, e15));
    out.store_row::<16>(q.mul_add(c, e15));
    let t = D::F32Vec::splat(d, 0.1483359875383474);
    let c = D::F32Vec::splat(d, 0.9891765099647810);
    let p = v1.neg_mul_add(t, u1);
    let q = u1.mul_add(t, v1);
    out.store_row::<1>(p.mul_add(c, e1));
    out.store_row::<30>(p.neg_mul_add(c, e1));
    out.store_row::<14>(q.mul_add(c, e14));
    out.store_row::<17>(q.neg_mul_add(c, e14));
    let t = D::F32Vec::splat(d, 0.2504869601913055);
    let c = D::F32Vec::splat(d, 0.9700312531945440);
    let p = v2.mul_add(t, u2);
    let q = u2.neg_mul_add(t, v2);
    out.store_row::<2>(p.mul_add(c, e2));
    out.store_row::<29>(p.neg_mul_add(c, e2));
    out.store_row::<13>(q.neg_mul_add(c, e13));
    out.store_row::<18>(q.mul_add(c, e13));
    let t = D::F32Vec::splat(d, 0.3578057213145241);
    let c = D::F32Vec::splat(d, 0.9415440651830208);
    let p = v3.neg_mul_add(t, u3);
    let q = u3.mul_add(t, v3);
    out.store_row::<3>(p.mul_add(c, e3));
    out.store_row::<28>(p.neg_mul_add(c, e3));
    out.store_row::<12>(q.mul_add(c, e12));
    out.store_row::<19>(q.neg_mul_add(c, e12));
    let t = D::F32Vec::splat(d, 0.4729647758913199);
    let c = D::F32Vec::splat(d, 0.9039892931234433);
    let p = v4.mul_add(t, u4);
    let q = u4.neg_mul_add(t, v4);
    out.store_row::<4>(p.mul_add(c, e4));
    out.store_row::<27>(p.neg_mul_add(c, e4));
    out.store_row::<11>(q.neg_mul_add(c, e11));
    out.store_row::<20>(q.mul_add(c, e11));
    let t = D::F32Vec::splat(d, 0.5993769336819237);
    let c = D::F32Vec::splat(d, 0.8577286100002721);
    let p = v5.neg_mul_add(t, u5);
    let q = u5.mul_add(t, v5);
    out.store_row::<5>(p.mul_add(c, e5));
    out.store_row::<26>(p.neg_mul_add(c, e5));
    out.store_row::<10>(q.mul_add(c, e10));
    out.store_row::<21>(q.neg_mul_add(c, e10));
    let t = D::F32Vec::splat(d, 0.7416505462720354);
    let c = D::F32Vec::splat(d, 0.8032075314806449);
    let p = v6.mul_add(t, u6);
    let q = u6.neg_mul_add(t, v6);
    out.store_row::<6>(p.mul_add(c, e6));
    out.store_row::<25>(p.neg_mul_add(c, e6));
    out.store_row::<9>(q.neg_mul_add(c, e9));
    out.store_row::<22>(q.mul_add(c, e9));
    let t = D::F32Vec::splat(d, 0.9063471690191470);
    let c = D::F32Vec::splat(d, 0.7409511253549591);
    let p = v7.neg_mul_add(t, u7);
    let q = u7.mul_add(t, v7);
    out.store_row::<7>(p.mul_add(c, e7));
    out.store_row::<24>(p.neg_mul_add(c, e7));
    out.store_row::<8>(q.mul_add(c, e8));
    out.store_row::<23>(q.neg_mul_add(c, e8));
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32_rowblock<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
) {
    assert!(data.len() >= 32);
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    let row_stride = 32 / D::F32Vec::LEN;
    let (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15) = idct_16(
        d,
        D::F32Vec::load_array(
            d,
            &data[row_stride * (0 % D::F32Vec::LEN) + (0 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (2 % D::F32Vec::LEN) + (2 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (4 % D::F32Vec::LEN) + (4 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (6 % D::F32Vec::LEN) + (6 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (8 % D::F32Vec::LEN) + (8 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (10 % D::F32Vec::LEN) + (10 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (12 % D::F32Vec::LEN) + (12 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (14 % D::F32Vec::LEN) + (14 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (16 % D::F32Vec::LEN) + (16 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (18 % D::F32Vec::LEN) + (18 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (20 % D::F32Vec::LEN) + (20 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (22 % D::F32Vec::LEN) + (22 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (24 % D::F32Vec::LEN) + (24 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (26 % D::F32Vec::LEN) + (26 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (28 % D::F32Vec::LEN) + (28 / D::F32Vec::LEN)],
        ),
        D::F32Vec::load_array(
            d,
            &data[row_stride * (30 % D::F32Vec::LEN) + (30 / D::F32Vec::LEN)],
        ),
    );
    let sqrt2 = D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let u0 = D::F32Vec::load_array(
        d,
        &data[row_stride * (1 % D::F32Vec::LEN) + (1 / D::F32Vec::LEN)],
    ) * sqrt2;
    let v0 = D::F32Vec::load_array(
        d,
        &data[row_stride * (31 % D::F32Vec::LEN) + (31 / D::F32Vec::LEN)],
    ) * sqrt2;
    let a = D::F32Vec::load_array(
        d,
        &data[row_stride * (3 % D::F32Vec::LEN) + (3 / D::F32Vec::LEN)],
    );
    let b = D::F32Vec::load_array(
        d,
        &data[row_stride * (5 % D::F32Vec::LEN) + (5 / D::F32Vec::LEN)],
    );
    let u1 = a + b;
    let v7 = a - b;
    let a = D::F32Vec::load_array(
        d,
        &data[row_stride * (7 % D::F32Vec::LEN) + (7 / D::F32Vec::LEN)],
    );
    let b = D::F32Vec::load_array(
        d,
        &data[row_stride * (9 % D::F32Vec::LEN) + (9 / D::F32Vec::LEN)],
    );
    let u2 = a + b;
    let v6 = a - b;
    let a = D::F32Vec::load_array(
        d,
        &data[row_stride * (11 % D::F32Vec::LEN) + (11 / D::F32Vec::LEN)],
    );
    let b = D::F32Vec::load_array(
        d,
        &data[row_stride * (13 % D::F32Vec::LEN) + (13 / D::F32Vec::LEN)],
    );
    let u3 = a + b;
    let v5 = a - b;
    let a = D::F32Vec::load_array(
        d,
        &data[row_stride * (15 % D::F32Vec::LEN) + (15 / D::F32Vec::LEN)],
    );
    let b = D::F32Vec::load_array(
        d,
        &data[row_stride * (17 % D::F32Vec::LEN) + (17 / D::F32Vec::LEN)],
    );
    let u4 = a + b;
    let v4 = a - b;
    let a = D::F32Vec::load_array(
        d,
        &data[row_stride * (19 % D::F32Vec::LEN) + (19 / D::F32Vec::LEN)],
    );
    let b = D::F32Vec::load_array(
        d,
        &data[row_stride * (21 % D::F32Vec::LEN) + (21 / D::F32Vec::LEN)],
    );
    let u5 = a + b;
    let v3 = a - b;
    let a = D::F32Vec::load_array(
        d,
        &data[row_stride * (23 % D::F32Vec::LEN) + (23 / D::F32Vec::LEN)],
    );
    let b = D::F32Vec::load_array(
        d,
        &data[row_stride * (25 % D::F32Vec::LEN) + (25 / D::F32Vec::LEN)],
    );
    let u6 = a + b;
    let v2 = a - b;
    let a = D::F32Vec::load_array(
        d,
        &data[row_stride * (27 % D::F32Vec::LEN) + (27 / D::F32Vec::LEN)],
    );
    let b = D::F32Vec::load_array(
        d,
        &data[row_stride * (29 % D::F32Vec::LEN) + (29 / D::F32Vec::LEN)],
    );
    let u7 = a + b;
    let v1 = a - b;
    let (u0, u1, u2, u3, u4, u5, u6, u7) = idct_8(d, u0, u1, u2, u3, u4, u5, u6, u7);
    let (v0, v1, v2, v3, v4, v5, v6, v7) = idct_8(d, v0, v1, v2, v3, v4, v5, v6, v7);
    let t = D::F32Vec::splat(d, 0.0491268497694673);
    let c = D::F32Vec::splat(d, 0.9987954562051724);
    let p = v0.mul_add(t, u0);
    let q = u0.neg_mul_add(t, v0);
    (p.mul_add(c, e0))
        .store_array(&mut data[row_stride * (0 % D::F32Vec::LEN) + (0 / D::F32Vec::LEN)]);
    (p.neg_mul_add(c, e0))
        .store_array(&mut data[row_stride * (31 % D::F32Vec::LEN) + (31 / D::F32Vec::LEN)]);
    (q.neg_mul_add(c, e15))
        .store_array(&mut data[row_stride * (15 % D::F32Vec::LEN) + (15 / D::F32Vec::LEN)]);
    (q.mul_add(c, e15))
        .store_array(&mut data[row_stride * (16 % D::F32Vec::LEN) + (16 / D::F32Vec::LEN)]);
    let t = D::F32Vec::splat(d, 0.1483359875383474);
    let c = D::F32Vec::splat(d, 0.9891765099647810);
    let p = v1.neg_mul_add(t, u1);
    let q = u1.mul_add(t, v1);
    (p.mul_add(c, e1))
        .store_array(&mut data[row_stride * (1 % D::F32Vec::LEN) + (1 / D::F32Vec::LEN)]);
    (p.neg_mul_add(c, e1))
        .store_array(&mut data[row_stride * (30 % D::F32Vec::LEN) + (30 / D::F32Vec::LEN)]);
    (q.mul_add(c, e14))
        .store_array(&mut data[row_stride * (14 % D::F32Vec::LEN) + (14 / D::F32Vec::LEN)]);
    (q.neg_mul_add(c, e14))
        .store_array(&mut data[row_stride * (17 % D::F32Vec::LEN) + (17 / D::F32Vec::LEN)]);
    let t = D::F32Vec::splat(d, 0.2504869601913055);
    let c = D::F32Vec::splat(d, 0.9700312531945440);
    let p = v2.mul_add(t, u2);
    let q = u2.neg_mul_add(t, v2);
    (p.mul_add(c, e2))
        .store_array(&mut data[row_stride * (2 % D::F32Vec::LEN) + (2 / D::F32Vec::LEN)]);
    (p.neg_mul_add(c, e2))
        .store_array(&mut data[row_stride * (29 % D::F32Vec::LEN) + (29 / D::F32Vec::LEN)]);
    (q.neg_mul_add(c, e13))
        .store_array(&mut data[row_stride * (13 % D::F32Vec::LEN) + (13 / D::F32Vec::LEN)]);
    (q.mul_add(c, e13))
        .store_array(&mut data[row_stride * (18 % D::F32Vec::LEN) + (18 / D::F32Vec::LEN)]);
    let t = D::F32Vec::splat(d, 0.3578057213145241);
    let c = D::F32Vec::splat(d, 0.9415440651830208);
    let p = v3.neg_mul_add(t, u3);
    let q = u3.mul_add(t, v3);
    (p.mul_add(c, e3))
        .store_array(&mut data[row_stride * (3 % D::F32Vec::LEN) + (3 / D::F32Vec::LEN)]);
    (p.neg_mul_add(c, e3))
        .store_array(&mut data[row_stride * (28 % D::F32Vec::LEN) + (28 / D::F32Vec::LEN)]);
    (q.mul_add(c, e12))
        .store_array(&mut data[row_stride * (12 % D::F32Vec::LEN) + (12 / D::F32Vec::LEN)]);
    (q.neg_mul_add(c, e12))
        .store_array(&mut data[row_stride * (19 % D::F32Vec::LEN) + (19 / D::F32Vec::LEN)]);
    let t = D::F32Vec::splat(d, 0.4729647758913199);
    let c = D::F32Vec::splat(d, 0.9039892931234433);
    let p = v4.mul_add(t, u4);
    let q = u4.neg_mul_add(t, v4);
    (p.mul_add(c, e4))
        .store_array(&mut data[row_stride * (4 % D::F32Vec::LEN) + (4 / D::F32Vec::LEN)]);
    (p.neg_mul_add(c, e4))
        .store_array(&mut data[row_stride * (27 % D::F32Vec::LEN) + (27 / D::F32Vec::LEN)]);
    (q.neg_mul_add(c, e11))
        .store_array(&mut data[row_stride * (11 % D::F32Vec::LEN) + (11 / D::F32Vec::LEN)]);
    (q.mul_add(c, e11))
        .store_array(&mut data[row_stride * (20 % D::F32Vec::LEN) + (20 / D::F32Vec::LEN)]);
    let t = D::F32Vec::splat(d, 0.5993769336819237);
    let c = D::F32Vec::splat(d, 0.8577286100002721);
    let p = v5.neg_mul_add(t, u5);
    let q = u5.mul_add(t, v5);
    (p.mul_add(c, e5))
        .store_array(&mut data[row_stride * (5 % D::F32Vec::LEN) + (5 / D::F32Vec::LEN)]);
    (p.neg_mul_add(c, e5))
        .store_array(&mut data[row_stride * (26 % D::F32Vec::LEN) + (26 / D::F32Vec::LEN)]);
    (q.mul_add(c, e10))
        .store_array(&mut data[row_stride * (10 % D::F32Vec::LEN) + (10 / D::F32Vec::LEN)]);
    (q.neg_mul_add(c, e10))
        .store_array(&mut data[row_stride * (21 % D::F32Vec::LEN) + (21 / D::F32Vec::LEN)]);
    let t = D::F32Vec::splat(d, 0.7416505462720354);
    let c = D::F32Vec::splat(d, 0.8032075314806449);
    let p = v6.mul_add(t, u6);
    let q = u6.neg_mul_add(t, v6);
    (p.mul_add(c, e6))
        .store_array(&mut data[row_stride * (6 % D::F32Vec::LEN) + (6 / D::F32Vec::LEN)]);
    (p.neg_mul_add(c, e6))
        .store_array(&mut data[row_stride * (25 % D::F32Vec::LEN) + (25 / D::F32Vec::LEN)]);
    (q.neg_mul_add(c, e9))
        .store_array(&mut data[row_stride * (9 % D::F32Vec::LEN) + (9 / D::F32Vec::LEN)]);
    (q.mul_add(c, e9))
        .store_array(&mut data[row_stride * (22 % D::F32Vec::LEN) + (22 / D::F32Vec::LEN)]);
    let t = D::F32Vec::splat(d, 0.9063471690191470);
    let c = D::F32Vec::splat(d, 0.7409511253549591);
    let p = v7.neg_mul_add(t, u7);
    let q = u7.mul_add(t, v7);
    (p.mul_add(c, e7))
        .store_array(&mut data[row_stride * (7 % D::F32Vec::LEN) + (7 / D::F32Vec::LEN)]);
    (p.neg_mul_add(c, e7))
        .store_array(&mut data[row_stride * (24 % D::F32Vec::LEN) + (24 / D::F32Vec::LEN)]);
    (q.mul_add(c, e8))
        .store_array(&mut data[row_stride * (8 % D::F32Vec::LEN) + (8 / D::F32Vec::LEN)]);
    (q.neg_mul_add(c, e8))
        .store_array(&mut data[row_stride * (23 % D::F32Vec::LEN) + (23 / D::F32Vec::LEN)]);
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32_trh<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
) {
    let row_stride = 16 / D::F32Vec::LEN;
    assert!(data.len() > 31 * row_stride);
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    let (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15) = idct_16(
        d,
        D::F32Vec::load_array(d, &data[row_stride * 0]),
        D::F32Vec::load_array(d, &data[row_stride * 4]),
        D::F32Vec::load_array(d, &data[row_stride * 8]),
        D::F32Vec::load_array(d, &data[row_stride * 12]),
        D::F32Vec::load_array(d, &data[row_stride * 16]),
        D::F32Vec::load_array(d, &data[row_stride * 20]),
        D::F32Vec::load_array(d, &data[row_stride * 24]),
        D::F32Vec::load_array(d, &data[row_stride * 28]),
        D::F32Vec::load_array(d, &data[row_stride * 1]),
        D::F32Vec::load_array(d, &data[row_stride * 5]),
        D::F32Vec::load_array(d, &data[row_stride * 9]),
        D::F32Vec::load_array(d, &data[row_stride * 13]),
        D::F32Vec::load_array(d, &data[row_stride * 17]),
        D::F32Vec::load_array(d, &data[row_stride * 21]),
        D::F32Vec::load_array(d, &data[row_stride * 25]),
        D::F32Vec::load_array(d, &data[row_stride * 29]),
    );
    let sqrt2 = D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let u0 = D::F32Vec::load_array(d, &data[row_stride * 2]) * sqrt2;
    let v0 = D::F32Vec::load_array(d, &data[row_stride * 31]) * sqrt2;
    let a = D::F32Vec::load_array(d, &data[row_stride * 6]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 10]);
    let u1 = a + b;
    let v7 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 14]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 18]);
    let u2 = a + b;
    let v6 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 22]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 26]);
    let u3 = a + b;
    let v5 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 30]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 3]);
    let u4 = a + b;
    let v4 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 7]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 11]);
    let u5 = a + b;
    let v3 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 15]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 19]);
    let u6 = a + b;
    let v2 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 23]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 27]);
    let u7 = a + b;
    let v1 = a - b;
    let (u0, u1, u2, u3, u4, u5, u6, u7) = idct_8(d, u0, u1, u2, u3, u4, u5, u6, u7);
    let (v0, v1, v2, v3, v4, v5, v6, v7) = idct_8(d, v0, v1, v2, v3, v4, v5, v6, v7);
    let t = D::F32Vec::splat(d, 0.0491268497694673);
    let c = D::F32Vec::splat(d, 0.9987954562051724);
    let p = v0.mul_add(t, u0);
    let q = u0.neg_mul_add(t, v0);
    (p.mul_add(c, e0)).store_array(&mut data[row_stride * 0]);
    (p.neg_mul_add(c, e0)).store_array(&mut data[row_stride * 31]);
    (q.neg_mul_add(c, e15)).store_array(&mut data[row_stride * 15]);
    (q.mul_add(c, e15)).store_array(&mut data[row_stride * 16]);
    let t = D::F32Vec::splat(d, 0.1483359875383474);
    let c = D::F32Vec::splat(d, 0.9891765099647810);
    let p = v1.neg_mul_add(t, u1);
    let q = u1.mul_add(t, v1);
    (p.mul_add(c, e1)).store_array(&mut data[row_stride * 1]);
    (p.neg_mul_add(c, e1)).store_array(&mut data[row_stride * 30]);
    (q.mul_add(c, e14)).store_array(&mut data[row_stride * 14]);
    (q.neg_mul_add(c, e14)).store_array(&mut data[row_stride * 17]);
    let t = D::F32Vec::splat(d, 0.2504869601913055);
    let c = D::F32Vec::splat(d, 0.9700312531945440);
    let p = v2.mul_add(t, u2);
    let q = u2.neg_mul_add(t, v2);
    (p.mul_add(c, e2)).store_array(&mut data[row_stride * 2]);
    (p.neg_mul_add(c, e2)).store_array(&mut data[row_stride * 29]);
    (q.neg_mul_add(c, e13)).store_array(&mut data[row_stride * 13]);
    (q.mul_add(c, e13)).store_array(&mut data[row_stride * 18]);
    let t = D::F32Vec::splat(d, 0.3578057213145241);
    let c = D::F32Vec::splat(d, 0.9415440651830208);
    let p = v3.neg_mul_add(t, u3);
    let q = u3.mul_add(t, v3);
    (p.mul_add(c, e3)).store_array(&mut data[row_stride * 3]);
    (p.neg_mul_add(c, e3)).store_array(&mut data[row_stride * 28]);
    (q.mul_add(c, e12)).store_array(&mut data[row_stride * 12]);
    (q.neg_mul_add(c, e12)).store_array(&mut data[row_stride * 19]);
    let t = D::F32Vec::splat(d, 0.4729647758913199);
    let c = D::F32Vec::splat(d, 0.9039892931234433);
    let p = v4.mul_add(t, u4);
    let q = u4.neg_mul_add(t, v4);
    (p.mul_add(c, e4)).store_array(&mut data[row_stride * 4]);
    (p.neg_mul_add(c, e4)).store_array(&mut data[row_stride * 27]);
    (q.neg_mul_add(c, e11)).store_array(&mut data[row_stride * 11]);
    (q.mul_add(c, e11)).store_array(&mut data[row_stride * 20]);
    let t = D::F32Vec::splat(d, 0.5993769336819237);
    let c = D::F32Vec::splat(d, 0.8577286100002721);
    let p = v5.neg_mul_add(t, u5);
    let q = u5.mul_add(t, v5);
    (p.mul_add(c, e5)).store_array(&mut data[row_stride * 5]);
    (p.neg_mul_add(c, e5)).store_array(&mut data[row_stride * 26]);
    (q.mul_add(c, e10)).store_array(&mut data[row_stride * 10]);
    (q.neg_mul_add(c, e10)).store_array(&mut data[row_stride * 21]);
    let t = D::F32Vec::splat(d, 0.7416505462720354);
    let c = D::F32Vec::splat(d, 0.8032075314806449);
    let p = v6.mul_add(t, u6);
    let q = u6.neg_mul_add(t, v6);
    (p.mul_add(c, e6)).store_array(&mut data[row_stride * 6]);
    (p.neg_mul_add(c, e6)).store_array(&mut data[row_stride * 25]);
    (q.neg_mul_add(c, e9)).store_array(&mut data[row_stride * 9]);
    (q.mul_add(c, e9)).store_array(&mut data[row_stride * 22]);
    let t = D::F32Vec::splat(d, 0.9063471690191470);
    let c = D::F32Vec::splat(d, 0.7409511253549591);
    let p = v7.neg_mul_add(t, u7);
    let q = u7.mul_add(t, v7);
    (p.mul_add(c, e7)).store_array(&mut data[row_stride * 7]);
    (p.neg_mul_add(c, e7)).store_array(&mut data[row_stride * 24]);
    (q.mul_add(c, e8)).store_array(&mut data[row_stride * 8]);
    (q.neg_mul_add(c, e8)).store_array(&mut data[row_stride * 23]);
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32_trh_to_out<D: SimdDescriptor>(
    d: D,
    data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray],
    out: &mut [f32],
    out_stride: usize,
) {
    let row_stride = 16 / D::F32Vec::LEN;
    assert!(data.len() > 31 * row_stride);
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    let mut out = FixedStridedF32Mut::<D, 32>::new(out, out_stride);
    let (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15) = idct_16(
        d,
        D::F32Vec::load_array(d, &data[row_stride * 0]),
        D::F32Vec::load_array(d, &data[row_stride * 4]),
        D::F32Vec::load_array(d, &data[row_stride * 8]),
        D::F32Vec::load_array(d, &data[row_stride * 12]),
        D::F32Vec::load_array(d, &data[row_stride * 16]),
        D::F32Vec::load_array(d, &data[row_stride * 20]),
        D::F32Vec::load_array(d, &data[row_stride * 24]),
        D::F32Vec::load_array(d, &data[row_stride * 28]),
        D::F32Vec::load_array(d, &data[row_stride * 1]),
        D::F32Vec::load_array(d, &data[row_stride * 5]),
        D::F32Vec::load_array(d, &data[row_stride * 9]),
        D::F32Vec::load_array(d, &data[row_stride * 13]),
        D::F32Vec::load_array(d, &data[row_stride * 17]),
        D::F32Vec::load_array(d, &data[row_stride * 21]),
        D::F32Vec::load_array(d, &data[row_stride * 25]),
        D::F32Vec::load_array(d, &data[row_stride * 29]),
    );
    let sqrt2 = D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let u0 = D::F32Vec::load_array(d, &data[row_stride * 2]) * sqrt2;
    let v0 = D::F32Vec::load_array(d, &data[row_stride * 31]) * sqrt2;
    let a = D::F32Vec::load_array(d, &data[row_stride * 6]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 10]);
    let u1 = a + b;
    let v7 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 14]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 18]);
    let u2 = a + b;
    let v6 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 22]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 26]);
    let u3 = a + b;
    let v5 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 30]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 3]);
    let u4 = a + b;
    let v4 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 7]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 11]);
    let u5 = a + b;
    let v3 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 15]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 19]);
    let u6 = a + b;
    let v2 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 23]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 27]);
    let u7 = a + b;
    let v1 = a - b;
    let (u0, u1, u2, u3, u4, u5, u6, u7) = idct_8(d, u0, u1, u2, u3, u4, u5, u6, u7);
    let (v0, v1, v2, v3, v4, v5, v6, v7) = idct_8(d, v0, v1, v2, v3, v4, v5, v6, v7);
    let t = D::F32Vec::splat(d, 0.0491268497694673);
    let c = D::F32Vec::splat(d, 0.9987954562051724);
    let p = v0.mul_add(t, u0);
    let q = u0.neg_mul_add(t, v0);
    out.store_row::<0>(p.mul_add(c, e0));
    out.store_row::<31>(p.neg_mul_add(c, e0));
    out.store_row::<15>(q.neg_mul_add(c, e15));
    out.store_row::<16>(q.mul_add(c, e15));
    let t = D::F32Vec::splat(d, 0.1483359875383474);
    let c = D::F32Vec::splat(d, 0.9891765099647810);
    let p = v1.neg_mul_add(t, u1);
    let q = u1.mul_add(t, v1);
    out.store_row::<1>(p.mul_add(c, e1));
    out.store_row::<30>(p.neg_mul_add(c, e1));
    out.store_row::<14>(q.mul_add(c, e14));
    out.store_row::<17>(q.neg_mul_add(c, e14));
    let t = D::F32Vec::splat(d, 0.2504869601913055);
    let c = D::F32Vec::splat(d, 0.9700312531945440);
    let p = v2.mul_add(t, u2);
    let q = u2.neg_mul_add(t, v2);
    out.store_row::<2>(p.mul_add(c, e2));
    out.store_row::<29>(p.neg_mul_add(c, e2));
    out.store_row::<13>(q.neg_mul_add(c, e13));
    out.store_row::<18>(q.mul_add(c, e13));
    let t = D::F32Vec::splat(d, 0.3578057213145241);
    let c = D::F32Vec::splat(d, 0.9415440651830208);
    let p = v3.neg_mul_add(t, u3);
    let q = u3.mul_add(t, v3);
    out.store_row::<3>(p.mul_add(c, e3));
    out.store_row::<28>(p.neg_mul_add(c, e3));
    out.store_row::<12>(q.mul_add(c, e12));
    out.store_row::<19>(q.neg_mul_add(c, e12));
    let t = D::F32Vec::splat(d, 0.4729647758913199);
    let c = D::F32Vec::splat(d, 0.9039892931234433);
    let p = v4.mul_add(t, u4);
    let q = u4.neg_mul_add(t, v4);
    out.store_row::<4>(p.mul_add(c, e4));
    out.store_row::<27>(p.neg_mul_add(c, e4));
    out.store_row::<11>(q.neg_mul_add(c, e11));
    out.store_row::<20>(q.mul_add(c, e11));
    let t = D::F32Vec::splat(d, 0.5993769336819237);
    let c = D::F32Vec::splat(d, 0.8577286100002721);
    let p = v5.neg_mul_add(t, u5);
    let q = u5.mul_add(t, v5);
    out.store_row::<5>(p.mul_add(c, e5));
    out.store_row::<26>(p.neg_mul_add(c, e5));
    out.store_row::<10>(q.mul_add(c, e10));
    out.store_row::<21>(q.neg_mul_add(c, e10));
    let t = D::F32Vec::splat(d, 0.7416505462720354);
    let c = D::F32Vec::splat(d, 0.8032075314806449);
    let p = v6.mul_add(t, u6);
    let q = u6.neg_mul_add(t, v6);
    out.store_row::<6>(p.mul_add(c, e6));
    out.store_row::<25>(p.neg_mul_add(c, e6));
    out.store_row::<9>(q.neg_mul_add(c, e9));
    out.store_row::<22>(q.mul_add(c, e9));
    let t = D::F32Vec::splat(d, 0.9063471690191470);
    let c = D::F32Vec::splat(d, 0.7409511253549591);
    let p = v7.neg_mul_add(t, u7);
    let q = u7.mul_add(t, v7);
    out.store_row::<7>(p.mul_add(c, e7));
    out.store_row::<24>(p.neg_mul_add(c, e7));
    out.store_row::<8>(q.mul_add(c, e8));
    out.store_row::<23>(q.neg_mul_add(c, e8));
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32_trq<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
) {
    let row_stride = 8 / D::F32Vec::LEN;
    assert!(data.len() > 31 * row_stride);
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15) = idct_16(
        d,
        D::F32Vec::load_array(d, &data[row_stride * 0]),
        D::F32Vec::load_array(d, &data[row_stride * 8]),
        D::F32Vec::load_array(d, &data[row_stride * 16]),
        D::F32Vec::load_array(d, &data[row_stride * 24]),
        D::F32Vec::load_array(d, &data[row_stride * 1]),
        D::F32Vec::load_array(d, &data[row_stride * 9]),
        D::F32Vec::load_array(d, &data[row_stride * 17]),
        D::F32Vec::load_array(d, &data[row_stride * 25]),
        D::F32Vec::load_array(d, &data[row_stride * 2]),
        D::F32Vec::load_array(d, &data[row_stride * 10]),
        D::F32Vec::load_array(d, &data[row_stride * 18]),
        D::F32Vec::load_array(d, &data[row_stride * 26]),
        D::F32Vec::load_array(d, &data[row_stride * 3]),
        D::F32Vec::load_array(d, &data[row_stride * 11]),
        D::F32Vec::load_array(d, &data[row_stride * 19]),
        D::F32Vec::load_array(d, &data[row_stride * 27]),
    );
    let sqrt2 = D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let u0 = D::F32Vec::load_array(d, &data[row_stride * 4]) * sqrt2;
    let v0 = D::F32Vec::load_array(d, &data[row_stride * 31]) * sqrt2;
    let a = D::F32Vec::load_array(d, &data[row_stride * 12]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 20]);
    let u1 = a + b;
    let v7 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 28]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 5]);
    let u2 = a + b;
    let v6 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 13]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 21]);
    let u3 = a + b;
    let v5 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 29]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 6]);
    let u4 = a + b;
    let v4 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 14]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 22]);
    let u5 = a + b;
    let v3 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 30]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 7]);
    let u6 = a + b;
    let v2 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 15]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 23]);
    let u7 = a + b;
    let v1 = a - b;
    let (u0, u1, u2, u3, u4, u5, u6, u7) = idct_8(d, u0, u1, u2, u3, u4, u5, u6, u7);
    let (v0, v1, v2, v3, v4, v5, v6, v7) = idct_8(d, v0, v1, v2, v3, v4, v5, v6, v7);
    let t = D::F32Vec::splat(d, 0.0491268497694673);
    let c = D::F32Vec::splat(d, 0.9987954562051724);
    let p = v0.mul_add(t, u0);
    let q = u0.neg_mul_add(t, v0);
    (p.mul_add(c, e0)).store_array(&mut data[row_stride * 0]);
    (p.neg_mul_add(c, e0)).store_array(&mut data[row_stride * 31]);
    (q.neg_mul_add(c, e15)).store_array(&mut data[row_stride * 15]);
    (q.mul_add(c, e15)).store_array(&mut data[row_stride * 16]);
    let t = D::F32Vec::splat(d, 0.1483359875383474);
    let c = D::F32Vec::splat(d, 0.9891765099647810);
    let p = v1.neg_mul_add(t, u1);
    let q = u1.mul_add(t, v1);
    (p.mul_add(c, e1)).store_array(&mut data[row_stride * 1]);
    (p.neg_mul_add(c, e1)).store_array(&mut data[row_stride * 30]);
    (q.mul_add(c, e14)).store_array(&mut data[row_stride * 14]);
    (q.neg_mul_add(c, e14)).store_array(&mut data[row_stride * 17]);
    let t = D::F32Vec::splat(d, 0.2504869601913055);
    let c = D::F32Vec::splat(d, 0.9700312531945440);
    let p = v2.mul_add(t, u2);
    let q = u2.neg_mul_add(t, v2);
    (p.mul_add(c, e2)).store_array(&mut data[row_stride * 2]);
    (p.neg_mul_add(c, e2)).store_array(&mut data[row_stride * 29]);
    (q.neg_mul_add(c, e13)).store_array(&mut data[row_stride * 13]);
    (q.mul_add(c, e13)).store_array(&mut data[row_stride * 18]);
    let t = D::F32Vec::splat(d, 0.3578057213145241);
    let c = D::F32Vec::splat(d, 0.9415440651830208);
    let p = v3.neg_mul_add(t, u3);
    let q = u3.mul_add(t, v3);
    (p.mul_add(c, e3)).store_array(&mut data[row_stride * 3]);
    (p.neg_mul_add(c, e3)).store_array(&mut data[row_stride * 28]);
    (q.mul_add(c, e12)).store_array(&mut data[row_stride * 12]);
    (q.neg_mul_add(c, e12)).store_array(&mut data[row_stride * 19]);
    let t = D::F32Vec::splat(d, 0.4729647758913199);
    let c = D::F32Vec::splat(d, 0.9039892931234433);
    let p = v4.mul_add(t, u4);
    let q = u4.neg_mul_add(t, v4);
    (p.mul_add(c, e4)).store_array(&mut data[row_stride * 4]);
    (p.neg_mul_add(c, e4)).store_array(&mut data[row_stride * 27]);
    (q.neg_mul_add(c, e11)).store_array(&mut data[row_stride * 11]);
    (q.mul_add(c, e11)).store_array(&mut data[row_stride * 20]);
    let t = D::F32Vec::splat(d, 0.5993769336819237);
    let c = D::F32Vec::splat(d, 0.8577286100002721);
    let p = v5.neg_mul_add(t, u5);
    let q = u5.mul_add(t, v5);
    (p.mul_add(c, e5)).store_array(&mut data[row_stride * 5]);
    (p.neg_mul_add(c, e5)).store_array(&mut data[row_stride * 26]);
    (q.mul_add(c, e10)).store_array(&mut data[row_stride * 10]);
    (q.neg_mul_add(c, e10)).store_array(&mut data[row_stride * 21]);
    let t = D::F32Vec::splat(d, 0.7416505462720354);
    let c = D::F32Vec::splat(d, 0.8032075314806449);
    let p = v6.mul_add(t, u6);
    let q = u6.neg_mul_add(t, v6);
    (p.mul_add(c, e6)).store_array(&mut data[row_stride * 6]);
    (p.neg_mul_add(c, e6)).store_array(&mut data[row_stride * 25]);
    (q.neg_mul_add(c, e9)).store_array(&mut data[row_stride * 9]);
    (q.mul_add(c, e9)).store_array(&mut data[row_stride * 22]);
    let t = D::F32Vec::splat(d, 0.9063471690191470);
    let c = D::F32Vec::splat(d, 0.7409511253549591);
    let p = v7.neg_mul_add(t, u7);
    let q = u7.mul_add(t, v7);
    (p.mul_add(c, e7)).store_array(&mut data[row_stride * 7]);
    (p.neg_mul_add(c, e7)).store_array(&mut data[row_stride * 24]);
    (q.mul_add(c, e8)).store_array(&mut data[row_stride * 8]);
    (q.neg_mul_add(c, e8)).store_array(&mut data[row_stride * 23]);
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32_trq_to_out<D: SimdDescriptor>(
    d: D,
    data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray],
    out: &mut [f32],
    out_stride: usize,
) {
    let row_stride = 8 / D::F32Vec::LEN;
    assert!(data.len() > 31 * row_stride);
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let mut out = FixedStridedF32Mut::<D, 32>::new(out, out_stride);
    let (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15) = idct_16(
        d,
        D::F32Vec::load_array(d, &data[row_stride * 0]),
        D::F32Vec::load_array(d, &data[row_stride * 8]),
        D::F32Vec::load_array(d, &data[row_stride * 16]),
        D::F32Vec::load_array(d, &data[row_stride * 24]),
        D::F32Vec::load_array(d, &data[row_stride * 1]),
        D::F32Vec::load_array(d, &data[row_stride * 9]),
        D::F32Vec::load_array(d, &data[row_stride * 17]),
        D::F32Vec::load_array(d, &data[row_stride * 25]),
        D::F32Vec::load_array(d, &data[row_stride * 2]),
        D::F32Vec::load_array(d, &data[row_stride * 10]),
        D::F32Vec::load_array(d, &data[row_stride * 18]),
        D::F32Vec::load_array(d, &data[row_stride * 26]),
        D::F32Vec::load_array(d, &data[row_stride * 3]),
        D::F32Vec::load_array(d, &data[row_stride * 11]),
        D::F32Vec::load_array(d, &data[row_stride * 19]),
        D::F32Vec::load_array(d, &data[row_stride * 27]),
    );
    let sqrt2 = D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let u0 = D::F32Vec::load_array(d, &data[row_stride * 4]) * sqrt2;
    let v0 = D::F32Vec::load_array(d, &data[row_stride * 31]) * sqrt2;
    let a = D::F32Vec::load_array(d, &data[row_stride * 12]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 20]);
    let u1 = a + b;
    let v7 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 28]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 5]);
    let u2 = a + b;
    let v6 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 13]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 21]);
    let u3 = a + b;
    let v5 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 29]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 6]);
    let u4 = a + b;
    let v4 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 14]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 22]);
    let u5 = a + b;
    let v3 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 30]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 7]);
    let u6 = a + b;
    let v2 = a - b;
    let a = D::F32Vec::load_array(d, &data[row_stride * 15]);
    let b = D::F32Vec::load_array(d, &data[row_stride * 23]);
    let u7 = a + b;
    let v1 = a - b;
    let (u0, u1, u2, u3, u4, u5, u6, u7) = idct_8(d, u0, u1, u2, u3, u4, u5, u6, u7);
    let (v0, v1, v2, v3, v4, v5, v6, v7) = idct_8(d, v0, v1, v2, v3, v4, v5, v6, v7);
    let t = D::F32Vec::splat(d, 0.0491268497694673);
    let c = D::F32Vec::splat(d, 0.9987954562051724);
    let p = v0.mul_add(t, u0);
    let q = u0.neg_mul_add(t, v0);
    out.store_row::<0>(p.mul_add(c, e0));
    out.store_row::<31>(p.neg_mul_add(c, e0));
    out.store_row::<15>(q.neg_mul_add(c, e15));
    out.store_row::<16>(q.mul_add(c, e15));
    let t = D::F32Vec::splat(d, 0.1483359875383474);
    let c = D::F32Vec::splat(d, 0.9891765099647810);
    let p = v1.neg_mul_add(t, u1);
    let q = u1.mul_add(t, v1);
    out.store_row::<1>(p.mul_add(c, e1));
    out.store_row::<30>(p.neg_mul_add(c, e1));
    out.store_row::<14>(q.mul_add(c, e14));
    out.store_row::<17>(q.neg_mul_add(c, e14));
    let t = D::F32Vec::splat(d, 0.2504869601913055);
    let c = D::F32Vec::splat(d, 0.9700312531945440);
    let p = v2.mul_add(t, u2);
    let q = u2.neg_mul_add(t, v2);
    out.store_row::<2>(p.mul_add(c, e2));
    out.store_row::<29>(p.neg_mul_add(c, e2));
    out.store_row::<13>(q.neg_mul_add(c, e13));
    out.store_row::<18>(q.mul_add(c, e13));
    let t = D::F32Vec::splat(d, 0.3578057213145241);
    let c = D::F32Vec::splat(d, 0.9415440651830208);
    let p = v3.neg_mul_add(t, u3);
    let q = u3.mul_add(t, v3);
    out.store_row::<3>(p.mul_add(c, e3));
    out.store_row::<28>(p.neg_mul_add(c, e3));
    out.store_row::<12>(q.mul_add(c, e12));
    out.store_row::<19>(q.neg_mul_add(c, e12));
    let t = D::F32Vec::splat(d, 0.4729647758913199);
    let c = D::F32Vec::splat(d, 0.9039892931234433);
    let p = v4.mul_add(t, u4);
    let q = u4.neg_mul_add(t, v4);
    out.store_row::<4>(p.mul_add(c, e4));
    out.store_row::<27>(p.neg_mul_add(c, e4));
    out.store_row::<11>(q.neg_mul_add(c, e11));
    out.store_row::<20>(q.mul_add(c, e11));
    let t = D::F32Vec::splat(d, 0.5993769336819237);
    let c = D::F32Vec::splat(d, 0.8577286100002721);
    let p = v5.neg_mul_add(t, u5);
    let q = u5.mul_add(t, v5);
    out.store_row::<5>(p.mul_add(c, e5));
    out.store_row::<26>(p.neg_mul_add(c, e5));
    out.store_row::<10>(q.mul_add(c, e10));
    out.store_row::<21>(q.neg_mul_add(c, e10));
    let t = D::F32Vec::splat(d, 0.7416505462720354);
    let c = D::F32Vec::splat(d, 0.8032075314806449);
    let p = v6.mul_add(t, u6);
    let q = u6.neg_mul_add(t, v6);
    out.store_row::<6>(p.mul_add(c, e6));
    out.store_row::<25>(p.neg_mul_add(c, e6));
    out.store_row::<9>(q.neg_mul_add(c, e9));
    out.store_row::<22>(q.mul_add(c, e9));
    let t = D::F32Vec::splat(d, 0.9063471690191470);
    let c = D::F32Vec::splat(d, 0.7409511253549591);
    let p = v7.neg_mul_add(t, u7);
    let q = u7.mul_add(t, v7);
    out.store_row::<7>(p.mul_add(c, e7));
    out.store_row::<24>(p.neg_mul_add(c, e7));
    out.store_row::<8>(q.mul_add(c, e8));
    out.store_row::<23>(q.neg_mul_add(c, e8));
}
