    .data
    
    .bss
    
    .text
    .global main
    
test_many_moves:
    # start of prologue
    addi sp, sp, -68
    sw ra, 44(sp)
    sw fp, 48(sp)
    addi fp, sp, 68
    # end of prologue
    
    # start of body
    li t0, 1
    mv t1, t0
    mv t0, t1
    mv t2, t0
    mv t3, t2
    mv t2, t3
    mv t3, t2
    mv t2, t3
    mv t3, t2
    li t2, 0
    mv t3, t2
    li t2, 0
    mv t4, t2
    sw t1, 52(sp)
    sw t0, 56(sp)
    sw t3, 60(sp)
    sw t4, 64(sp)
_L1:
    li t0, 3000
    lw t1, 64(sp)
    slt t2, t1, t0
    sw t1, 64(sp)
    beq x0, t2, _L3
    lw t0, 52(sp)
    mv t1, t0
    mv t2, t1
    mv t1, t2
    lw t2, 60(sp)
    add t3, t2, t1
    mv t2, t3
    lw t1, 56(sp)
    mv t3, t1
    mv t4, t3
    mv t3, t4
    mv t4, t3
    mv t3, t4
    mv t4, t3
    add t3, t2, t4
    mv t2, t3
    li t3, 1
    lw t4, 64(sp)
    add t5, t4, t3
    mv t4, t5
    sw t0, 52(sp)
    sw t2, 60(sp)
    sw t1, 56(sp)
    sw t4, 64(sp)
_L2:
    j _L1
_L3:
    lw t0, 60(sp)
    mv a0, t0
    j test_many_moves_exit
    # end of body
    
test_many_moves_exit:
    # start of epilogue
    lw ra, 44(sp)
    lw fp, 48(sp)
    addi sp, sp, 68
    # end of epilogue
    
    ret
    
main:
    # start of prologue
    addi sp, sp, -52
    sw ra, 44(sp)
    sw fp, 48(sp)
    addi fp, sp, 52
    # end of prologue
    
    # start of body
    call test_many_moves
    mv t0, a0
    mv a0, t0
    j main_exit
    # end of body
    
main_exit:
    # start of epilogue
    lw ra, 44(sp)
    lw fp, 48(sp)
    addi sp, sp, 52
    # end of epilogue
    
    ret
    

