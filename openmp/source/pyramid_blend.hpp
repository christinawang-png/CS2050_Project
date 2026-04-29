// pyramid_blend.hpp
#pragma once
#include <vector>

using Image = std::vector<std::vector<float>>;

void laplacian_blend_serial(const Image &A, const Image &B, Image &out);
void laplacian_blend_omp(const Image &A, const Image &B, Image &out);