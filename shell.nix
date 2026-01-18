/*
 *
 */

{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = with pkgs; [
    pkg-config
    gcc
    gdb
    glm
    cudaPackages_12_8.cuda_cudart
    cudaPackages_12_8.cuda_nvcc
    cudaPackages_12_8.cuda_cccl
  ];

  shellHook = ''
    export CMAKE_PREFIX_PATH=${pkgs.cmake}:${pkgs.pkg-config};
  '';
}
