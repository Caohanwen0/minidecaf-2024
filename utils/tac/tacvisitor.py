from __future__ import annotations

from .tacinstr import *


class TACVisitor:
     def visitOther(self, instr: TACInstr) -> None:
          pass

     def visitAssign(self, instr: Assign) -> None:
          self.visitOther(instr)

     def visitLoadImm4(self, instr: LoadImm4) -> None:
          self.visitOther(instr)

     def visitUnary(self, instr: Unary) -> None:
          self.visitOther(instr)

     def visitBinary(self, instr: Binary) -> None:
          self.visitOther(instr)

     def visitBranch(self, instr: Branch) -> None:
          self.visitOther(instr)

     def visitCondBranch(self, instr: CondBranch) -> None:
          self.visitOther(instr)

     def visitReturn(self, instr: Return) -> None:
          self.visitOther(instr)

     def visitMemo(self, instr: Memo) -> None:
          self.visitOther(instr)

     def visitMark(self, instr: Mark) -> None:
          self.visitOther(instr)

     # stage 6
     def visitLoadFromStack(self, instr: LoadFromStack) -> None:
        """
        处理从栈加载的 TAC 指令（LoadFromStack）。
        默认实现把它当作其它未特别处理的指令处理（调用 visitOther）。
        如果某个具体的 visitor 需要把它转成底层指令（例如 riscv selector），
        那个 visitor 可以覆盖此方法。
        """
        self.visitOther(instr)

     def visitStoreToStack(self, instr: StoreToStack) -> None:
        """
        处理存到栈的 TAC 指令（StoreToStack）。
        默认实现把它当作其它未特别处理的指令处理（调用 visitOther）。
        """
        self.visitOther(instr)