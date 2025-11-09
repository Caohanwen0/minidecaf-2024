from typing import Protocol, TypeVar, cast

from frontend.ast.node import Node, NullType
from frontend.ast.tree import *
from frontend.ast.visitor import RecursiveVisitor, Visitor
from frontend.scope.globalscope import GlobalScope
from frontend.scope.scope import Scope, ScopeKind
from frontend.scope.scopestack import ScopeStack # stage 2 # step 6
from frontend.symbol.funcsymbol import FuncSymbol
from frontend.symbol.symbol import Symbol
from frontend.symbol.varsymbol import VarSymbol
from frontend.type.array import ArrayType
from frontend.type.type import DecafType
from utils.error import *
from utils.riscv import MAX_INT

"""
The namer phase: resolve all symbols defined in the abstract 
syntax tree and store them in symbol tables (i.e. scopes).
"""


class Namer(Visitor[ScopeStack, None]):
    def __init__(self) -> None:
        self.arrays = {}
        self.p_arrays = []

    # Entry of this phase
    def transform(self, program: Program) -> Program:
        # Global scope. You don't have to consider it until Step 6.
        program.globalScope = GlobalScope
        ctx = ScopeStack(program.globalScope)

        program.accept(self, ctx)
        return program

    def visitProgram(self, program: Program, ctx: ScopeStack) -> None:
        # Check if the 'main' function is missing
        if not program.hasMainFunc():
            raise DecafNoMainFuncError()

        # for func in program.functions().values():
        for func in program.children:
            func.accept(self, ctx)

    def visitFunction(self, func: Function, ctx: ScopeStack) -> None:
        # func.body.accept(self, ctx)
        # stage 4
        if GlobalScope.lookup(func.ident.value): 
            raise DecafDeclConflictError(func.ident.value)
        symbol = FuncSymbol(func.ident.value, func.ret_t.type, GlobalScope)
        for param in func.params.children:
            symbol.addParaType(param.var_t)
        GlobalScope.declare(symbol)
        func.setattr('symbol', symbol)

        ctx.open()
        self.arrays = {}
        self.p_arrays = []
        func.params.accept(self, ctx)
        for index, param in enumerate(func.params.children):
            if isinstance(param.ident.getattr('type'), ArrayType):
                self.p_arrays.append(param.getattr('symbol'))
        for child in func.body.children:
            child.accept(self, ctx)
        func.arrays = self.arrays
        self.arrays = {}
        func.p_arrays = self.p_arrays
        self.p_arrays = []
        ctx.close()

    def visitBlock(self, block: Block, ctx: ScopeStack) -> None:
        '''
        when opening up a new block, we need to open a new scope, and push it onto the stack.
        when exiting a block, we need to pop the current scope from the stack.
        '''
        # stage 2 # step 6
        assert isinstance(ctx, ScopeStack), "ctx is not a ScopeStack"
        ctx.open() # stage 3
        for child in block:
            child.accept(self, ctx)
        # stage 2 # step 6
        ctx.close()

    # stage 4
    def visitParameter(self, param: Parameter, ctx: ScopeStack) -> None:
        if ctx.lookup(param.ident.value):
            raise DecafDeclConflictError(param.ident.value)
        if param.init_dim:
            for index, dim in enumerate(param.init_dim):
                if index == 0 and dim is NULL:
                    continue
                if dim.value <= 0:
                    raise DecafBadArraySizeError()
            decl_type = ArrayType.multidim(param.var_t.type, *[dim.value if dim else None for dim in param.init_dim])
            symbol = VarSymbol(param.ident.value, decl_type)
        else:
            symbol = VarSymbol(param.ident.value, param.var_t.type)
        ctx.declare(symbol)
        param.setattr("symbol", symbol)
        param.ident.setattr('type', symbol.type)

    # stage 4
    def visitParameterList(self, params: ParameterList, ctx: ScopeStack) -> None:
        for param in params.children:
            param.accept(self, ctx)

    def visitExpressionList(self, exprs: ExpressionList, ctx: ScopeStack) -> None:
        for expr in exprs.children:
            expr.accept(self, ctx)

    # stage 4
    def visitCall(self, call: Call, ctx: ScopeStack) -> None:
        if ctx.lookup(call.ident.value):
            raise DecafBadFuncCallError(call.ident.value)

        func = GlobalScope.lookup(call.ident.value)
        if not func or not func.isFunc:
            raise DecafUndefinedFuncError(call.ident.value)
        if func.parameterNum != len(call.args):
            raise DecafBadFuncCallError(call.ident.value)

        call.ident.setattr('symbol', func)
        call.setattr('type', func.type)
        for arg in call.args:
            arg.accept(self, ctx)

    def visitReturn(self, stmt: Return, ctx: ScopeStack) -> None:
        stmt.expr.accept(self, ctx)
        # stagr 4
        if stmt.expr.getattr('type') != INT:
            raise DecafBadReturnTypeError()

    # stage 3
    def visitFor(self, stmt: For, ctx: ScopeStack) -> None:
        """
        1. Open a local scope for stmt.init.
        2. Visit stmt.init, stmt.cond, stmt.update.
        3. Open a loop in ctx (for validity checking of break/continue)
        4. Visit body of the loop.
        5. Close the loop and the local scope.
        """
        ctx.open()
        stmt.init.accept(self, ctx)
        stmt.cond.accept(self, ctx)
        stmt.update.accept(self, ctx)
        #! check the validity of `Break` or `Continue`
        # stage 3 step 8
        ctx.enterLoop()
        stmt.body.accept(self, ctx)
        ctx.exitLoop()
        ctx.close()

    def visitIf(self, stmt: If, ctx: ScopeStack) -> None:
        stmt.cond.accept(self, ctx)
        stmt.then.accept(self, ctx)

        # check if the else branch exists
        if not stmt.otherwise is NULL:
            stmt.otherwise.accept(self, ctx)

    def visitWhile(self, stmt: While, ctx: ScopeStack) -> None:
        # stage 3
        # add looping counting 
        stmt.cond.accept(self, ctx)
        ctx.enterLoop()
        stmt.body.accept(self, ctx)
        ctx.exitLoop()

    def visitBreak(self, stmt: Break, ctx: ScopeStack) -> None:
        """
        You need to check if it is currently within the loop.
        To do this, you may need to check 'visitWhile'.

        if not in a loop:
            raise DecafBreakOutsideLoopError()
        """
        # stage 3
        if not ctx.insideLoop(): # if not in a loop#
            raise DecafBreakOutsideLoopError()
        ctx.exitLoop() # loop counting -1
        # raise NotImplementedError

    # stage 3
    def visitContinue(self, stmt: Continue, ctx: ScopeStack) -> None:
        """
        1. Refer to the implementation of visitBreak.
        """
        if not ctx.insideLoop():
            raise DecafContinueOutsideLoopError()

    def visitDeclaration(self, decl: Declaration, ctx: ScopeStack) -> None:
        """
        1. Use ctx.lookup to find if a variable with the same name has been declared.
        2. If not, build a new VarSymbol, and put it into the current scope using ctx.declare.
        3. Set the 'symbol' attribute of decl.
        4. If there is an initial value, visit it.
        """
        # stage 2 # step 6
        if ctx.lookup(decl.ident.value) is not None: # if the variable has been declared
            raise DecafDeclConflictError(decl.ident.value)
        
        # decl_var = VarSymbol(decl.ident.value, decl.var_t, ctx.isGlobalScope()) # create a new VarSymbol
        if decl.init_dim:
            for dim in decl.init_dim:
                if dim.value <= 0:
                    raise DecafBadArraySizeError()
            decl_type = ArrayType.multidim(decl.var_t.type, *[dim.value for dim in decl.init_dim])
            decl_var = VarSymbol(decl.ident.value, decl_type)
            self.arrays[decl.ident.value] = decl_var
        else:
            decl_type = decl.var_t.type
            decl_var = VarSymbol(decl.ident.value, decl_type)
        
        if ctx.isGlobalScope(): # if in the global scope
            decl_var.isGlobal = True # redundant line here 
            if decl.init_expr is not None:
                decl_var.initValue = decl.init_expr.value
            elif decl.var_t == INT: # 特别的，对于int全局变量，如果没有初始化值，那么默认初始化为0
                decl_var.setInitValue(0)
        ctx.declare(decl_var) # 将变量加入符号表
        decl.setattr('symbol', decl_var) # 设置symbol属性
        decl.setattr('type', decl_var.type) # 设置type属性
        decl.ident.type = decl_var.type # 设置ident的type属性
        if decl.init_expr is not None:
            decl.init_expr.accept(self, ctx) # 访问初始化表达式
        return
        # raise NotImplementedError
    # stage 4
    def visitIndexExpr(self, expr: IndexExpr, ctx: ScopeStack) -> None:
        if isinstance(expr.base, Identifier) and not ctx.lookupOverStack(expr.base.value):
            raise DecafUndefinedVarError(expr.base.value)
        expr.base.accept(self, ctx)
        expr.index.accept(self, ctx)
        #! 根据 base 类型设置 expr 的类型
        if isinstance(expr.base, Identifier):
            expr.setattr('type', expr.base.getattr('symbol').type.indexed)
        else:
            expr.setattr('type', expr.base.getattr('type').indexed)

    def visitAssignment(self, expr: Assignment, ctx: ScopeStack) -> None:
        """
        1. Refer to the implementation of visitBinary.
        """
        # # stage 2 # step 6
        # value = expr.lhs.value
        # symbol = ctx.lookupOverStack(value) # lookup the symbol for the identifier
        # if symbol is None:
        #     raise DecafUndefinedVarError(value) # 未定义变量
        
        # expr.lhs.setattr('symbol', symbol) # 设置symbol属性
        # self.visitBinary(expr, ctx) # 访问二元表达式
        # return 
        if (not isinstance(expr.lhs, Identifier)) and (not isinstance(expr.lhs, IndexExpr)):
            raise DecafBadAssignTypeError()
        self.visitBinary(expr, ctx)
        

    def visitUnary(self, expr: Unary, ctx: ScopeStack) -> None:
        expr.operand.accept(self, ctx)
        # stage 4
        if expr.operand.getattr('type') != INT:
            raise DecafTypeMismatchError()
        expr.setattr('type', INT)

    def visitBinary(self, expr: Binary, ctx: ScopeStack) -> None:
        expr.lhs.accept(self, ctx)
        expr.rhs.accept(self, ctx)
        # stage 4 
        if isinstance(expr.lhs.getattr('type'), ArrayType):
            raise DecafTypeMismatchError()
        if expr.lhs.getattr('type') != expr.rhs.getattr('type'):
            raise DecafTypeMismatchError()
        expr.setattr('type', expr.lhs.getattr('type'))

    def visitCondExpr(self, expr: ConditionExpression, ctx: ScopeStack) -> None:
        """
        1. Refer to the implementation of visitBinary.
        """
        # stage 3
        # step 7
        expr.cond.accept(self, ctx)
        expr.then.accept(self, ctx)
        expr.otherwise.accept(self, ctx)
        # raise NotImplementedError
        if expr.then.getattr('type') != expr.otherwise.getattr('type'):
            raise DecafTypeMismatchError()
        expr.setattr('type', INT)

    def visitIdentifier(self, ident: Identifier, ctx: ScopeStack) -> None:
        """
        1. Use ctx.lookup to find the symbol corresponding to ident.
        2. If it has not been declared, raise a DecafUndefinedVarError.
        3. Set the 'symbol' attribute of ident.
        """
        # stage 2
        symbol = ctx.lookupOverStack(ident.value) # lookup the symbol for the identifier
        
        if symbol is None: # if the symbol is not found
            raise DecafUndefinedVarError(ident.value)
        
        ident.setattr('symbol', symbol)
        # stage 2 # step 6
        ident.setattr('type', symbol.type)
        return 
        # raise NotImplementedError

    def visitIntLiteral(self, expr: IntLiteral, ctx: ScopeStack) -> None:
        value = expr.value
        expr.setattr('type', INT) # stage 2 # step 6
        if value > MAX_INT:
            raise DecafBadIntValueError(value)
