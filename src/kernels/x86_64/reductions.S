    .text

    # System V AMD64: left in %rdi, right in %rsi, count in %rdx.
    # Both functions return a double in %xmm0.

    .p2align 4
    .globl cml_dot_avx2
    .type cml_dot_avx2, @function
cml_dot_avx2:
    vxorpd  %ymm0, %ymm0, %ymm0
    cmpq    $4, %rdx
    jb      .Ldot_tail
    cmpq    $8, %rdx
    jb      .Ldot_four
    vxorpd  %ymm1, %ymm1, %ymm1

    .p2align 4
.Ldot_eight:
    vmovupd  (%rdi), %ymm2
    vmovupd  (%rsi), %ymm3
    vmovupd  32(%rdi), %ymm4
    vmovupd  32(%rsi), %ymm5
    vmulpd   %ymm3, %ymm2, %ymm2
    vmulpd   %ymm5, %ymm4, %ymm4
    vaddpd   %ymm2, %ymm0, %ymm0
    vaddpd   %ymm4, %ymm1, %ymm1
    addq     $64, %rdi
    addq     $64, %rsi
    subq     $8, %rdx
    cmpq     $8, %rdx
    jae      .Ldot_eight
    vaddpd   %ymm1, %ymm0, %ymm0
    cmpq     $4, %rdx
    jb       .Ldot_reduce

.Ldot_four:
    vmovupd  (%rdi), %ymm2
    vmovupd  (%rsi), %ymm3
    vmulpd   %ymm3, %ymm2, %ymm2
    vaddpd   %ymm2, %ymm0, %ymm0
    addq     $32, %rdi
    addq     $32, %rsi
    subq     $4, %rdx

.Ldot_reduce:
    # Sum opposite halves, then add adjacent lanes into the low lane.
    vpermpd  $0x4e, %ymm0, %ymm2
    vaddpd   %ymm2, %ymm0, %ymm0
    vpermpd  $0xb1, %ymm0, %ymm2
    vaddsd   %xmm2, %xmm0, %xmm0

.Ldot_tail:
    testq    %rdx, %rdx
    je       .Ldot_done
.Ldot_one:
    vmovsd   (%rdi), %xmm2
    vmulsd   (%rsi), %xmm2, %xmm2
    vaddsd   %xmm2, %xmm0, %xmm0
    addq     $8, %rdi
    addq     $8, %rsi
    decq     %rdx
    jne      .Ldot_one
.Ldot_done:
    vzeroupper
    ret
    .size cml_dot_avx2, .-cml_dot_avx2

    .p2align 4
    .globl cml_squared_distance_avx2
    .type cml_squared_distance_avx2, @function
cml_squared_distance_avx2:
    vxorpd  %ymm0, %ymm0, %ymm0
    cmpq    $4, %rdx
    jb      .Ldistance_tail
    cmpq    $8, %rdx
    jb      .Ldistance_four
    vxorpd  %ymm1, %ymm1, %ymm1

    .p2align 4
.Ldistance_eight:
    vmovupd  (%rdi), %ymm2
    vmovupd  (%rsi), %ymm3
    vmovupd  32(%rdi), %ymm4
    vmovupd  32(%rsi), %ymm5
    vsubpd   %ymm3, %ymm2, %ymm2
    vsubpd   %ymm5, %ymm4, %ymm4
    vmulpd   %ymm2, %ymm2, %ymm2
    vmulpd   %ymm4, %ymm4, %ymm4
    vaddpd   %ymm2, %ymm0, %ymm0
    vaddpd   %ymm4, %ymm1, %ymm1
    addq     $64, %rdi
    addq     $64, %rsi
    subq     $8, %rdx
    cmpq     $8, %rdx
    jae      .Ldistance_eight
    vaddpd   %ymm1, %ymm0, %ymm0
    cmpq     $4, %rdx
    jb       .Ldistance_reduce

.Ldistance_four:
    vmovupd  (%rdi), %ymm2
    vmovupd  (%rsi), %ymm3
    vsubpd   %ymm3, %ymm2, %ymm2
    vmulpd   %ymm2, %ymm2, %ymm2
    vaddpd   %ymm2, %ymm0, %ymm0
    addq     $32, %rdi
    addq     $32, %rsi
    subq     $4, %rdx

.Ldistance_reduce:
    # Sum opposite halves, then add adjacent lanes into the low lane.
    vpermpd  $0x4e, %ymm0, %ymm2
    vaddpd   %ymm2, %ymm0, %ymm0
    vpermpd  $0xb1, %ymm0, %ymm2
    vaddsd   %xmm2, %xmm0, %xmm0

.Ldistance_tail:
    testq    %rdx, %rdx
    je       .Ldistance_done
.Ldistance_one:
    vmovsd   (%rdi), %xmm2
    vsubsd   (%rsi), %xmm2, %xmm2
    vmulsd   %xmm2, %xmm2, %xmm2
    vaddsd   %xmm2, %xmm0, %xmm0
    addq     $8, %rdi
    addq     $8, %rsi
    decq     %rdx
    jne      .Ldistance_one
.Ldistance_done:
    vzeroupper
    ret
    .size cml_squared_distance_avx2, .-cml_squared_distance_avx2

    # System V AMD64: y in %rdi, x in %rsi, alpha in %xmm0, count in %rdx.
    # y += alpha*x. x/y may be disjoint or exactly equal; no FMA or alignment requirement.
    .p2align 4
    .globl cml_axpy_avx2
    .type cml_axpy_avx2, @function
cml_axpy_avx2:
    testq   %rdx, %rdx
    je      .Laxpy_done
    vbroadcastsd %xmm0, %ymm0
    cmpq    $8, %rdx
    jb      .Laxpy_four

    .p2align 4
.Laxpy_eight:
    vmulpd  (%rsi), %ymm0, %ymm1
    vmulpd  32(%rsi), %ymm0, %ymm2
    vaddpd  (%rdi), %ymm1, %ymm1
    vaddpd  32(%rdi), %ymm2, %ymm2
    vmovupd %ymm1, (%rdi)
    vmovupd %ymm2, 32(%rdi)
    addq    $64, %rdi
    addq    $64, %rsi
    subq    $8, %rdx
    cmpq    $8, %rdx
    jae     .Laxpy_eight

.Laxpy_four:
    cmpq    $4, %rdx
    jb      .Laxpy_tail
    vmulpd  (%rsi), %ymm0, %ymm1
    vaddpd  (%rdi), %ymm1, %ymm1
    vmovupd %ymm1, (%rdi)
    addq    $32, %rdi
    addq    $32, %rsi
    subq    $4, %rdx

.Laxpy_tail:
    testq   %rdx, %rdx
    je      .Laxpy_done
.Laxpy_one:
    vmulsd  (%rsi), %xmm0, %xmm1
    vaddsd  (%rdi), %xmm1, %xmm1
    vmovsd  %xmm1, (%rdi)
    addq    $8, %rdi
    addq    $8, %rsi
    decq    %rdx
    jne     .Laxpy_one
.Laxpy_done:
    vzeroupper
    ret
    .size cml_axpy_avx2, .-cml_axpy_avx2

    .section .note.GNU-stack,"",@progbits
