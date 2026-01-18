#pragma once

#ifdef __CUDACC__
    #define ACC __host__ __device__
#else
    #define ACC
#endif
