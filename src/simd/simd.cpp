
// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "simd.h"

#include <cpuinfo.h>

namespace vsag {

SimdStatus
setup_simd() {
    SimdStatus ret;
    const bool cpuinfo_ok = SimdStatus::Init();

    if (cpuinfo_ok && cpuinfo_has_x86_sse()) {
        ret.runtime_has_sse = true;
#ifndef ENABLE_SSE
    }
#else
    }
    ret.dist_support_sse = true;
#endif

    if (cpuinfo_ok && cpuinfo_has_x86_avx()) {
        ret.runtime_has_avx = true;
#ifndef ENABLE_AVX
    }
#else
    }
    ret.dist_support_avx = true;
#endif

    if (SimdStatus::RuntimeSupportsAVX2()) {
        ret.runtime_has_avx2 = true;
#ifndef ENABLE_AVX2
    }
#else
    }
    ret.dist_support_avx2 = true;
#endif

    ret.runtime_has_avxvnni = SimdStatus::RuntimeSupportsAVX2() && cpuinfo_has_x86_avxvnni();
#ifdef ENABLE_PIPNN_AVX_VNNI
    ret.dist_support_avxvnni = true;
#endif

    if (SimdStatus::RuntimeSupportsAVX512()) {
        ret.runtime_has_avx512f = true;
        ret.runtime_has_avx512dq = true;
        ret.runtime_has_avx512bw = true;
        ret.runtime_has_avx512vl = true;
#ifndef ENABLE_AVX512
    }
#else
    }
    ret.dist_support_avx512f = true;
    ret.dist_support_avx512dq = true;
    ret.dist_support_avx512bw = true;
    ret.dist_support_avx512vl = true;
#endif

    ret.runtime_has_avx512vnni =
        SimdStatus::RuntimeSupportsAVX512() && cpuinfo_has_x86_avx512vnni();
#ifdef ENABLE_PIPNN_AVX512_VNNI
    ret.dist_support_avx512vnni = true;
#endif

    ret.runtime_has_avx512vpopcntdq = cpuinfo_has_x86_avx512vpopcntdq();
#ifdef ENABLE_AVX512VPOPCNTDQ
    ret.dist_support_avx512vpopcntdq = true;
#endif

    if (cpuinfo_ok && cpuinfo_has_arm_neon()) {
        ret.runtime_has_neon = true;
#ifndef ENABLE_NEON
    }
#else
    }
    ret.dist_support_neon = true;
#endif

    ret.runtime_has_neondotprod =
        cpuinfo_ok && cpuinfo_has_arm_neon() && cpuinfo_has_arm_neon_dot();
#ifdef ENABLE_PIPNN_NEON_DOTPROD
    ret.dist_support_neondotprod = true;
#endif

    if (cpuinfo_ok && cpuinfo_has_arm_sve()) {
        ret.runtime_has_sve = true;
#ifndef ENABLE_SVE
    }
#else
    }
    ret.dist_support_sve = true;
#endif

#if defined(ENABLE_AMX)
    // Runtime AMX support requires both the CPUID feature bits and a
    // successful XFEATURE_XTILEDATA permission grant from the kernel.
    // SimdStatus::SupportAMX() encapsulates both checks.
    if (SimdStatus::SupportAMX()) {
        ret.runtime_has_amx = true;
    }
    ret.dist_support_amx = true;
    // AMX-BF16 is a strict superset feature; SupportAMXBF16() also performs
    // the AMX permission grant via SupportAMX().
    if (SimdStatus::SupportAMXBF16()) {
        ret.runtime_has_amx_bf16 = true;
    }
    ret.dist_support_amx_bf16 = true;
#endif

    return ret;
}

}  // namespace vsag
