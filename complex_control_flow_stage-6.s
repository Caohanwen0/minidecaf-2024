    .data
    
    .bss
    
    .text
    .global main
    
test_many_moves:
    # start of prologue
    addi sp, sp, -52
    sw ra, 44(sp)
    sw fp, 48(sp)
    addi fp, sp, 52
    # end of prologue
    
    # start of body
    li t0, 1
    mv t0, t0
    mv t4, t0
    mv t1, t4
    mv t1, t1
    mv t1, t1
    mv t1, t1
    mv t1, t1
    mv t1, t1
    li t2, 0
    mv t2, t2
    li t3, 0
    mv t3, t3
_L1:
    li t1, 3000
    slt t1, t3, t1
    beq x0, t1, _L3
    mv t1, t0
    mv t1, t1
    mv t1, t1
    add t2, t2, t1
    mv t2, t2
    mv t4, t4
    mv t1, t4
    mv t1, t1
    mv t1, t1
    mv t1, t1
    mv t1, t1
    add t2, t2, t1
    mv t2, t2
    li t1, 1
    add t3, t3, t1
    mv t3, t3
_L2:
    j _L1
_L3:
    mv a0, t2
    j test_many_moves_exit
    # end of body
    
test_many_moves_exit:
    # start of epilogue
    lw ra, 44(sp)
    lw fp, 48(sp)
    addi sp, sp, 52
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
    

