# backend/reg/bruteregalloc.py
import random
from typing import Dict, Set, List, Optional, Tuple, Iterable

from backend.dataflow.basicblock import BasicBlock, BlockKind
from backend.dataflow.cfg import CFG
from backend.dataflow.loc import Loc
from backend.reg.regalloc import RegAlloc
from backend.riscv.riscvasmemitter import RiscvAsmEmitter, RiscvSubroutineEmitter
from backend.subroutineinfo import SubroutineInfo
from utils.riscv import Riscv
from utils.tac.reg import Reg
from utils.tac.temp import Temp
from utils.tac.tacop import InstrKind  # stage 4
from utils.tac.tacinstr import TACInstr, Assign, LoadImm4, Unary, Binary, Param, Call, Return, Mark  # stage 6
from utils.tac.backendinstr import BackendInstr # stage 6


"""
Iterated Register Coalescing (IRC) implementation skeleton.

This file defines all interfaces / data structures required for a full IRC
implementation (Chaitin/Briggs/George + Iterated Coalescing with significant-degree
improvement as described in TOPLAS'1996).

Currently methods contain only placeholders and documentation. After you inspect
this interface I'll implement them incrementally.

High-level mapping to paper pseudocode:
- Main()       -> method: main_allocate() called inside accept()
- Liveness     -> already available in graph via external LivenessAnalyzer
- Build()      -> build_interference_graph()
- MkWorklist() -> init_worklists()
- Simplify()   -> simplify()
- Coalesce()   -> coalesce()
- Freeze()     -> freeze()
- SelectSpill()-> select_spill()
- AssignColors()-> assign_colors()
- RewriteProgram()-> rewrite_program()

We also implement Required helper utilities: AddEdge, Adjacent, NodeMoves, OK, Conservative, Combine, GetAlias, etc.
"""

# backend/reg/bruteregalloc.py
"""
Iterated Register Coalescing 实现（完整）
- 完整实现了论文 TOPLAS'1996: Iterated Register Coalescing 的数据结构与主流程
- 包含 significant-degree 改进（当邻居中 significant 节点数 < K 则允许合并）
- 支持在发生 spill 时 rewrite 程序（RewriteProgram），并在内部重建 CFG + 重新运行 Liveness
- 需要 asm.py 将 TACFunc 传入 accept(...)： reg_alloc.accept(cfg, info, func)
- 需要在 TAC 层新增 LoadFromStack / StoreToStack（或用现有等价实现）；并在 RiscvAsmEmitter 中翻译为 NativeLoadWord/NativeStoreWord
"""

# NOTE: 我们将在 rewrite_program 处使用两个新的 TACInstr 类（LoadFromStack / StoreToStack）
# 你需要在 utils/tac/tacinstr.py 中定义它们，或在这里另外导入已有等价类。
# TODO: add these two classes to utils/tac/tacinstr.py:
# class LoadFromStack(TACInstr):
#     def __init__(self, dst: Temp, slot: int):
#         super().__init__(InstrKind.SEQ, [dst], [], None)
#         self.slot = slot
#     def __str__(self): return "%s = LOAD_STACK %d" % (self.dsts[0], self.slot)
# class StoreToStack(TACInstr):
#     def __init__(self, src: Temp, slot: int):
#         super().__init__(InstrKind.SEQ, [], [src], None)
#         self.slot = slot
#     def __str__(self): return "STORE_STACK %s -> %d" % (self.srcs[0], self.slot)
#
# And in RiscvAsmEmitter.RiscvInstrSelector you must handle them, e.g.:
# def visitLoadFromStack(self, instr): self.seq.append(Riscv.NativeLoadWord(instr.dsts[0], Riscv.SP, instr.slot))
# def visitStoreToStack(self, instr): self.seq.append(Riscv.NativeStoreWord(instr.srcs[0], Riscv.SP, instr.slot))


# -----------------------------
# Helper data structures for IRC
# -----------------------------

class Move:
    """
    表示一条 copy 指令（u := v）在图上的抽象，用于 coalescing 阶段。
    src_node / dst_node 存放 IGNode（对应 temp）
    """
    def __init__(self, instr: TACInstr, src_idx: int, dst_idx: int):
        # instr: 原始 TAC 指令对象（仅作记录/调试）
        self.instr = instr
        self.src_idx = src_idx
        self.dst_idx = dst_idx
        # 下面两个字段会在 build_interference_graph 时建立引用到 IGNode
        self.src_node: Optional['IGNode'] = None
        self.dst_node: Optional['IGNode'] = None

    def __hash__(self):
        return hash((self.src_idx, self.dst_idx, id(self.instr)))

    def __eq__(self, other):
        return isinstance(other, Move) and (self.src_idx, self.dst_idx, id(self.instr)) == (other.src_idx, other.dst_idx, id(other.instr))

    def __repr__(self):
        return f"Move(src={self.src_idx}, dst={self.dst_idx})"


class IGNode:
    """
    Interference Graph 的节点，代表一个临时变量（Temp）
    属性：
    - temp_index: 对应 Temp.index
    - adj: 邻接集合（保存邻居的 temp.index）；代表冲突边（无向）
    - move_list: 与这个节点相关的 move 集合（Move 实例）
    - alias: 合并后指向的 node（coalesced 时使用）
    - color: 被分配的颜色（整数 0..K-1）
    - precolored: 是否为预着色（机器寄存器）；在本项目中暂时无预着色（除非你有 precolored nodes）
    - significant: 是否为 significant-degree（degree >= K），用于改进的合并判定
    """
    def __init__(self, temp_index: int):
        self.temp_index = temp_index
        self.adj: Set[int] = set()  # 邻居 temp.index 集合
        self.move_list: Set[Move] = set()
        self.alias: Optional['IGNode'] = None
        self.color: Optional[int] = None
        self.precolored: bool = False
        self.significant: bool = False

    def __hash__(self):
        return hash(self.temp_index)

    def __eq__(self, other):
        return isinstance(other, IGNode) and self.temp_index == other.temp_index

    def degree(self) -> int:
        return len(self.adj)

    def __repr__(self):
        return f"IGNode(t{self.temp_index}, deg={self.degree()}, sig={self.significant})"


class InterferenceGraph:
    """
    整个冲突图容器，维护 nodes map(temp.index -> IGNode) 以及 adjSet（用于快速查重）
    提供论文中伪代码所需的常用操作：
    - add_node(temp_index)
    - add_edge(u_node, v_node)
    - adjacent(node) -> list of IGNode neighbors
    - all_node_indices()
    - node_moves(node, activeMoves, worklistMoves)
    - move_related(node, activeMoves, worklistMoves)
    - ok(t, r) 以及 conservative(nodes)
    - combine(u, v) : 将 v 合并到 u（实际合并在 RegAlloc.combine 中做）
    - get_alias(node) : 递归返回最终 alias
    """
    def __init__(self):
        self.nodes: Dict[int, IGNode] = {}  # temp.index -> IGNode
        self.adjSet: Set[Tuple[int, int]] = set()  # 存双向键 (u,v) 和 (v,u)
        # 用于快速查找 move -> set(node) 情况（可选）
        self.moves: Set[Move] = set()

    def add_node(self, temp_index: int) -> IGNode:
        if temp_index not in self.nodes:
            self.nodes[temp_index] = IGNode(temp_index)
        return self.nodes[temp_index]

    def get_node(self, temp_index: int) -> Optional[IGNode]:
        return self.nodes.get(temp_index, None)

    def all_node_indices(self) -> Iterable[int]:
        return list(self.nodes.keys())

    def add_edge(self, u: IGNode, v: IGNode):
        """
        添加无向边 (u,v) （在 adjSet 中记录成有序元组以避免重复）
        """
        if u.temp_index == v.temp_index:
            return
        pair = (u.temp_index, v.temp_index)
        rev = (v.temp_index, u.temp_index)
        if pair in self.adjSet:
            return
        self.adjSet.add(pair)
        self.adjSet.add(rev)
        u.adj.add(v.temp_index)
        v.adj.add(u.temp_index)

    def adjacent(self, node: IGNode) -> List[IGNode]:
        return [self.nodes[idx] for idx in list(node.adj)]

    def add_move(self, move: Move):
        self.moves.add(move)
        # link move to nodes if nodes exist
        if move.src_idx in self.nodes:
            n = self.nodes[move.src_idx]
            n.move_list.add(move)
            move.src_node = n
        if move.dst_idx in self.nodes:
            n = self.nodes[move.dst_idx]
            n.move_list.add(move)
            move.dst_node = n

    def node_moves(self, node: IGNode, activeMoves: Set[Move], worklistMoves: Set[Move]) -> Set[Move]:
        """
        返回 node 相关的、且在 activeMoves ∪ worklistMoves 中的 move
        """
        res = set()
        for m in node.move_list:
            if (m in activeMoves) or (m in worklistMoves):
                res.add(m)
        return res

    def move_related(self, node: IGNode, activeMoves: Set[Move], worklistMoves: Set[Move]) -> bool:
        return len(self.node_moves(node, activeMoves, worklistMoves)) > 0

    def ok(self, t: IGNode, r: IGNode, K: int) -> bool:
        # OK(t, r) in pseudo: degree[t] < K or t in precolored or (t,r) ∈ adjSet
        if t.precolored:
            return True
        if t.degree() < K:
            return True
        if r.temp_index in t.adj:
            return True
        return False

    def conservative(self, nodes: Set[IGNode], K: int) -> bool:
        # Conservative pseudo: count nodes in `nodes` with degree >= K; if count < K return True
        k = 0
        for n in nodes:
            if n.degree() >= K:
                k += 1
        return (k < K)

    def get_alias(self, n: IGNode) -> IGNode:
        # GetAlias(n) recursive: if n in coalesced nodes, return alias(n) else n
        # Here we follow paper's alias mapping semantics: climb alias chain
        cur = n
        while cur.alias is not None:
            cur = cur.alias
        return cur


# -----------------------------
# BruteRegAlloc (IRC) 主体
# -----------------------------

class BruteRegAlloc(RegAlloc):
    def __init__(self, emitter: RiscvAsmEmitter) -> None:
        super().__init__(emitter)
        # compatibility fields (some仍保留以便其他模块能读)
        self.bindings: Dict[int, Reg] = {}
        self.maxNumParams = 8

        # IRC-specific fields
        self.K: int = len(self.emitter.allocatableRegs)  # 可用颜色数
        self.ig: Optional[InterferenceGraph] = None

        # worklists/sets per paper
        self.precolored: Set[IGNode] = set()
        self.initial: Set[IGNode] = set()
        self.simplify_worklist: Set[IGNode] = set()
        self.freeze_worklist: Set[IGNode] = set()
        self.spill_worklist: Set[IGNode] = set()
        self.spilled_nodes: Set[IGNode] = set()
        self.coalesced_nodes: Set[IGNode] = set()
        self.colored_nodes: Set[IGNode] = set()
        self.select_stack: List[IGNode] = []

        # move sets
        self.coalesced_moves: Set[Move] = set()
        self.constrained_moves: Set[Move] = set()
        self.frozen_moves: Set[Move] = set()
        self.worklist_moves: Set[Move] = set()
        self.active_moves: Set[Move] = set()

        # mapping temp.index -> IGNode
        self._node_map: Dict[int, IGNode] = {}

        # spilled slots map: temp.index -> slot offset (relative to SP)
        self.spilled_temps_info: Dict[int, int] = {}

        # helper: ensure regs initial flags
        for reg in emitter.allocatableRegs:
            reg.used = False
            reg.occupied = False
            reg.temp = None

        # placeholders updated each accept invocation
        self.info: Optional[SubroutineInfo] = None
        self.graph: Optional[CFG] = None
        self.func = None  # TACFunc, set when passed in accept()


    # -------------------------
    # accept: main entry
    # -------------------------
    def accept(self, graph: CFG, info: SubroutineInfo, func=None) -> None:
        """
        主流程（Main）：
        1) Build() -> build_interference_graph(graph, info, func)
        2) MkWorklist()
        3) Loop: Simplify / Coalesce / Freeze / SelectSpill
        4) AssignColors()
        5) If spilledNodes != {} -> RewriteProgram() -> rebuild CFG & repeat
        6) 否则 Emit colored code（emit_colored_code）
        """
        # 保存引用，便于 rewrite_program 中修改 func
        self.info = info
        self.graph = graph
        self.func = func  # 必须在 asm.py 中传入 TACFunc，详情见上方说明
        # main iter loop: 论文里的 Main() 循环，直到没有 spill
        while True:
            # 1. Build interference graph & collect moves
            self.build_interference_graph(self.graph, self.info)
            # 2. Make worklists
            self.mk_worklist()
            # 3. main loop
            while (len(self.simplify_worklist) > 0) or (len(self.worklist_moves) > 0) or (len(self.freeze_worklist) > 0) or (len(self.spill_worklist) > 0):
                if len(self.simplify_worklist) > 0:
                    self.simplify()
                elif len(self.worklist_moves) > 0:
                    self.coalesce()
                elif len(self.freeze_worklist) > 0:
                    self.freeze()
                elif len(self.spill_worklist) > 0:
                    self.select_spill()

            # 4. assign colors
            self.assign_colors()
            # 5. check spills
            if len(self.spilled_nodes) == 0:
                # success: emit code using colors
                self.emit_colored_code(self.graph, self.info)
                return
            else:
                # If AssignColors produces spills, then RewriteProgram allocates memory locations for the spilled temporaries and inserts store and fetch instructions to access
                # them. These stores and fetches are to newly created temporaries (albeit with tiny
                # live ranges), so the Main loop must be performed on the altered graph.

                # rewrite program to spill temporaries
                # rewrite_program will modify self.func (TACFunc) in-place
                # and must ensure new temporaries are added and self.info/graph updated accordingly
                # IMPORTANT: rewrite_program requires self.func (TACFunc) to be provided
                if self.func is None:
                    raise RuntimeError("rewrite_program requires TACFunc object to be passed to reg_alloc.accept(...). Please change asm.py to call reg_alloc.accept(cfg, info, func).")
                # perform rewrite: create new temps, insert loads/stores
                # self.dump_current_tac(tag="before_rewrite")
                self.rewrite_program()
                # self.dump_current_tac(tag="after_rewrite")
                # After rewrite_program, we must rebuild CFG and run liveness again.
                # We assume rewrite_program either:
                #   A) updated self.func.instrSeq in-place and left them available via emitter.selectInstr
                #   B) or returned a new instruction sequence and set self.graph/self.info appropriately.
                #
                # Here we will rebuild CFG and recompute liveness before next iteration.
                from backend.dataflow.cfgbuilder import CFGBuilder
                from backend.dataflow.livenessanalyzer import LivenessAnalyzer
                builder = CFGBuilder()
                pair = self.emitter.selectInstr(self.func)  # returns (instr_seq, info); selectInstr uses TACFunc
                # NOTE: emitter.selectInstr expects a TACFunc and returns (seq, SubroutineInfo);
                # we assume it will update self.info appropriately; if not, we set info above to returned pair[1]
                # print("[DEBUG accept] selected instrs:")
                # for instr in pair[0]:
                #     print("   ", instr)
                new_cfg = builder.buildFrom(pair[0])
                analyzer = LivenessAnalyzer()
                analyzer.accept(new_cfg)
                # update local references
                self.graph = new_cfg
                self.info = pair[1]
                # loop again (build_interference_graph will use new graph)

    # -------------------------
    # build_interference_graph
    # -------------------------
    def build_interference_graph(self, graph: CFG, info: SubroutineInfo) -> None:
        """
        根据 CFG 与每个 loc 的 liveOut 构建冲突图，并收集 move 指令（worklist_moves）。
        使用 LivenessAnalyzer 的结果（loc.liveOut / loc.liveIn 已经由外部算出并挂在每个 loc 上）。
        主要流程（与论文 Build() 对应）：
        for each block b:
            live = liveOut(b)
            for each instr I in reverse order:
                if isMove(I):
                    live = live \ use(I)
                    for n in def(I) ∪ use(I):
                        moveList[n].add(I)
                    worklistMoves.add(I)
                live = live ∪ def(I)
                for d in def(I):
                    for l in live:
                        addEdge(l,d)
                live = use(I) ∪ (live \ def(I))
        另外：会把所有出现在程序中的 temps 建成节点，并且给每个节点设置 move_list、degree、significant 等属性
        """
        ig = InterferenceGraph()
        moves_set: Set[Move] = set()
        # for bb_index, bb in enumerate(graph.nodes):
        #     print(f"[DEBUG (begining of build_interference_graph) CFG] bb_index={bb_index} label={getattr(bb,'label',None)} kind={getattr(bb,'kind',None)} #locs={len(getattr(bb,'locs',[]))} liveOut={getattr(bb,'liveOut',None)} preds={getattr(bb,'preds',None)} succs={getattr(bb,'succs',None)}")
        #     for li, loc in enumerate(bb.allSeq()):
        #         print(f"    loc[{li}]: {loc.instr}  class={loc.instr.__class__.__name__}")

        # 🔑 关键修改：为函数参数添加相互干涉边
        # 函数参数在函数开始时都是活跃的，因此应该相互干涉
        for i in range(min(info.numArgs, self.maxNumParams)):
            for j in range(i + 1, min(info.numArgs, self.maxNumParams)):
                param_i = ig.add_node(i)
                param_j = ig.add_node(j)
                ig.add_edge(param_i, param_j)
                # 注释：这确保了函数参数不会被分配到同一个寄存器

        for bb in graph.nodes:
            live: Set[int] = set(getattr(bb, "liveOut", set()))

            for loc in bb.backwardIterator():
                instr = loc.instr
                uses = instr.getRead()
                defs = instr.getWritten()
                # print("[DEBUG build_ig] instr:", instr, " uses:", uses, " defs:", defs, "class:", instr.__class__.__name__)

                # 判断 move 指令
                is_move = False
                if hasattr(instr, "isMoveInstruction") and callable(getattr(instr, "isMoveInstruction")):
                    try:
                        is_move = instr.isMoveInstruction()
                    except Exception:
                        is_move = False

                if is_move:
                    # 对 move 指令，先从 live 中移除 src
                    for u in uses:
                        live.discard(u)
                    # 建立 Move 并收集
                    if len(uses) >= 1 and len(defs) >= 1:
                        mv = Move(instr, uses[0], defs[0])
                        moves_set.add(mv)
                        ig.add_node(uses[0])
                        ig.add_node(defs[0])
                        ig.add_move(mv)

                # 对每个 def d，添加与 live 的干涉边
                for d in defs:
                    dnode = ig.add_node(d)
                    # 与 live 中所有 temp 干涉
                    for l in list(live):
                        lnode = ig.add_node(l)
                        ig.add_edge(lnode, dnode)

                # 更新 live 集合：live = use ∪ (live - def)
                for d in defs:
                    live.discard(d)
                for u in uses:
                    live.add(u)

        # 确保所有 Temp 都在节点列表中
        for bb in graph.nodes:
            for loc in bb.iterator():
                for i in loc.instr.getRead():
                    ig.add_node(i)
                for j in loc.instr.getWritten():
                    ig.add_node(j)

        # 绑定 moves 到节点
        for mv in moves_set:
            mv.src_node = ig.get_node(mv.src_idx)
            mv.dst_node = ig.get_node(mv.dst_idx)
            if mv.src_node:
                mv.src_node.move_list.add(mv)
            if mv.dst_node:
                mv.dst_node.move_list.add(mv)

        # 标记 significant
        for idx in ig.all_node_indices():
            node = ig.get_node(idx)
            node.significant = (node.degree() >= self.K)

        # 保存结果
        self.ig = ig
        self.worklist_moves = set(moves_set)



    # -------------------------
    # mk_worklist: 初始化工作集（把 initial 分配入 simplify/freeze/spill）
    # -------------------------
    def mk_worklist(self):
        """
        将所有 initial 节点（非 precolored）分配到 simplifyWorklist / freezeWorklist / spillWorklist
        依据：
          - degree >= K -> spillWorklist
          - move_related -> freezeWorklist
          - else -> simplifyWorklist
        """
        self.simplify_worklist.clear()
        self.freeze_worklist.clear()
        self.spill_worklist.clear()
        self.select_stack.clear()
        self.precolored.clear()
        self.initial = set()

        # 清除之前的标记
        for idx in self.ig.all_node_indices():
            node = self.ig.get_node(idx)
            if node is not None:
                node._removed_in_simplify = False

        # 收集所有非预着色节点
        for idx in self.ig.all_node_indices():
            node = self.ig.get_node(idx)
            if node.precolored:
                self.precolored.add(node)
            else:
                self.initial.add(node)

        # 根据有效度数分类
        for n in list(self.initial):
            effective_degree = self.calculate_effective_degree(n)
            if effective_degree >= self.K:
                self.spill_worklist.add(n)
            elif self.ig.move_related(n, self.active_moves, self.worklist_moves):
                self.freeze_worklist.add(n)
            else:
                self.simplify_worklist.add(n)

    # -------------------------
    # Simplify
    # -------------------------
    def simplify(self):
        """
        从 simplify_worklist 中选一个节点 n，push 到 select_stack，
        并对其所有邻居 m 调用 DecrementDegree(m)
        """
        n = self.simplify_worklist.pop()
        self.select_stack.append(n)
        
        # 🔑 关键修复：为了正确实现论文的语义，我们需要：
        # 1. 标记节点 n 为"已移除"状态（不参与度数计算）
        # 2. 对邻居调用 decrement_degree，传入正确的"减少前度数"
        
        # 标记节点为已移除（用于度数计算）
        n._removed_in_simplify = True
        
        for m in self.ig.adjacent(n):
            # 计算 m 在 n 被移除前的度数
            old_degree = self.calculate_effective_degree(m)
            # 调用 decrement_degree，传入减少前的度数
            self.decrement_degree(m, old_degree)

    def calculate_effective_degree(self, node: IGNode) -> int:
        """
        计算节点的有效度数，排除已在 select_stack 中的邻居
        这确保度数计算与论文语义一致
        """
        effective_degree = 0
        for neighbor_idx in node.adj:
            neighbor = self.ig.get_node(neighbor_idx)
            if neighbor is not None:
                # 排除已经在 select_stack 中的节点（即已被 simplify 移除的）
                if not getattr(neighbor, '_removed_in_simplify', False):
                    # 排除已合并的节点
                    if neighbor not in self.coalesced_nodes:
                        effective_degree += 1
        return effective_degree
    
    def decrement_degree(self, m: IGNode, old_degree: Optional[int] = None):
        """
        论文伪代码
        -------------------
        procedure DecrementDegree(m) 
            let d = degree[m] 
            degree[m] := d-1 
            if d = K then 
                EnableMoves({m} ∪ Adjacent(m)) 
                spillWorklist := spillWorklist \ {m} 
                if MoveRelated(m) then 
                    freezeWorklist := freezeWorklist ∪ {m} 
                else 
                    simplifyWorklist := simplifyWorklist ∪ {m}

        映射到本实现的接口 (伪代码 -> 我们的字段/函数)
        ------------------------------------------------
        - degree[m]          -> computed via m.degree() (通常 len(adj(m))) 或者由调用方在删除边后更新
        - K                  -> self.K
        - EnableMoves(S)     -> self.enable_moves(S)  # 接受一个节点集合
        - Adjacent(m)        -> self.ig.adjacent(m)  # 返回邻接节点集合/可迭代
        - spillWorklist      -> self.spill_worklist   # set of IGNode
        - freezeWorklist     -> self.freeze_worklist  # set of IGNode
        - simplifyWorklist   -> self.simplify_worklist# set of IGNode
        - MoveRelated(m)     -> self.ig.move_related(m, self.active_moves, self.worklist_moves)
        （注意：move_related 可能需要访问 active/worklist moves 集合）

        我们实现对应的伪代码（语义准确、修复 if-else 悬挂）
        -------------------------------------------------------
        def decrement_degree(m):
            old_deg = m.degree()            # degree 在外部边删除后应当已经减少了 1（或这里先读旧值，视调用约定）
            # WARNING: this function should be called exactly when degree decreases by 1.
            if old_deg == self.K:          # 当旧度数正好为 K（表示现在变为 K-1）
                nodes = {m} ∪ Adjacent(m)
                EnableMoves(nodes)
                spillWorklist := spillWorklist \ {m}    # 无条件移除（如果不存在也无害）
                if MoveRelated(m):
                    freezeWorklist := freezeWorklist ∪ {m}
                else:
                    simplifyWorklist := simplifyWorklist ∪ {m}
            # end
        """

        if old_degree is None:
            # 回退到原来的计算方式（用于兼容性）
            old_degree = self.calculate_effective_degree(m)
        
        # 论文条件：if d = K then（d 是减少前的度数）
        if old_degree == self.K:
            # 启用 m 及其邻居的 moves
            nodes = set([m]) | set(self.ig.adjacent(m))
            self.enable_moves(nodes)

            # 从 spill_worklist 中移除 m
            self.spill_worklist.discard(m)

            # 根据是否与 move 关联，把 m 放入相应工作列表
            if self.ig.move_related(m, self.active_moves, self.worklist_moves):
                self.freeze_worklist.add(m)
            else:
                self.simplify_worklist.add(m)

    def enable_moves(self, nodes: Set[IGNode]):
        """
        对每个 node，检查其相关 move，如果在 activeMoves -> 移到 worklistMoves
        """
        for n in nodes:
            for m in list(n.move_list):
                if m in self.active_moves:
                    self.active_moves.discard(m)
                    self.worklist_moves.add(m)

    def add_worklist(self, u: IGNode):
        """
        AddWorkList(u): 如果 u 不是 precolored 且没有 move_related 且 degree < K，则将其移入 simplifyWorklist
        """
        effective_degree = self.calculate_effective_degree(u)
        if (not u.precolored) and (not self.ig.move_related(u, self.active_moves, self.worklist_moves)) and (effective_degree < self.K):
            if u in self.freeze_worklist:
                self.freeze_worklist.discard(u)
            self.simplify_worklist.add(u)

    # -------------------------
    # Coalesce（合并尝试）
    # -------------------------
    def coalesce(self):
        """
        Coalesce 阶段：从 worklistMoves 取一个 move m，尝试合并
        按论文伪码实现 OK / Conservative 判定，并加入 significant-degree 的改进：
          - 统计 Adjacent(u) ∪ Adjacent(v) 中有多少个 significant 节点
          - 如果 < K -> 安全合并
        """
        m = next(iter(self.worklist_moves))
        self.worklist_moves.discard(m)
        x = self.ig.get_alias(m.src_node) if m.src_node is not None else None
        y = self.ig.get_alias(m.dst_node) if m.dst_node is not None else None
        if x is None or y is None:
            self.frozen_moves.add(m)
            return

        # 确保预着色节点作为u
        u = x
        v = y
        if y.precolored:
            u = y
            v = x

        if u == v:
            self.coalesced_moves.add(m)
            self.add_worklist(u)
            return

        # 约束检查：如果v是预着色或u和v相邻
        if v.precolored or (v.temp_index in u.adj):
            self.constrained_moves.add(m)
            self.add_worklist(u)
            self.add_worklist(v)
            return

        # 统计与u或v相连的所有significant-degree邻居数量
        adj_u_nodes = set(self.ig.adjacent(u))  # 返回IGNode对象列表
        adj_v_nodes = set(self.ig.adjacent(v))  # 返回IGNode对象列表
        all_neighbors = adj_u_nodes | adj_v_nodes
        
        # 统计significant-degree邻居（使用有效度数）
        sig_count = 0
        for neighbor in all_neighbors:
            effective_degree = self.calculate_effective_degree(neighbor)
            if effective_degree >= self.K:
                sig_count += 1

        # 合并判断
        if u.precolored:
            # 对于预着色节点，使用OK测试
            ok_all = True
            for t in self.ig.adjacent(v):
                if not self.ig.ok(t, u, self.K):
                    ok_all = False
                    break
            
            # 如果significant邻居数 < K，也可以合并
            if ok_all or (sig_count < self.K):
                self.coalesced_moves.add(m)
                self.combine(u, v)
                self.add_worklist(u)
            else:
                self.active_moves.add(m)
        else:
            # 非预着色节点：使用保守测试或significant-degree改进
            # 保守测试：统计度数>=K的邻居
            conservative_count = 0
            for neighbor in all_neighbors:
                if neighbor.degree() >= self.K:
                    conservative_count += 1
            
            # 论文改进：使用significant-degree或传统保守测试
            if (conservative_count < self.K) or (sig_count < self.K):
                self.coalesced_moves.add(m)
                self.combine(u, v)
                self.add_worklist(u)
            else:
                self.active_moves.add(m)

    def combine(self, u: IGNode, v: IGNode):
        """
        Combine(u, v) in paper: 把 v 合并到 u。
        - 将 v 从 freeze/spill 等集合中移除
        - v.alias := u
        - 将 v 的 move_list 合并到 u
        - 对 v 的所有邻居 t，addEdge(t,u) 并 DecrementDegree(t)
        - 若 degree[u] >= K 则移动到 spillWorklist
        """
        if v in self.freeze_worklist:
            self.freeze_worklist.discard(v)
        if v in self.spill_worklist:
            self.spill_worklist.discard(v)
        
        # mark coalesced
        self.coalesced_nodes.add(v)
        v.alias = u
        
        # move moves
        for m in list(v.move_list):
            u.move_list.add(m)
            if m.src_node == v:
                m.src_node = u
            if m.dst_node == v:
                m.dst_node = u
        
        # 处理边的合并和度数更新
        for t_idx in list(v.adj):
            tnode = self.ig.get_node(t_idx)
            if tnode is None or tnode in self.coalesced_nodes:
                continue
            
            # 计算t在边被添加前的有效度数
            old_degree = self.calculate_effective_degree(tnode)
            
            # 添加边(t,u)
            self.ig.add_edge(tnode, u)
            
            # 调用decrement_degree（因为v被移除，t的有效度数减少）
            self.decrement_degree(tnode, old_degree)
        
        # 更新u的significance（使用有效度数）
        u.significant = (self.calculate_effective_degree(u) >= self.K)
        
        # 如果u度数过高，移到spill列表
        if self.calculate_effective_degree(u) >= self.K:
            if u in self.freeze_worklist:
                self.freeze_worklist.discard(u)
            self.spill_worklist.add(u)

    # -------------------------
    # Freeze & FreezeMoves
    # -------------------------
    def freeze(self):
        """
        从 freezeWorklist 中选 node u，移动到 simplifyWorklist 并调用 FreezeMoves(u)
        """
        u = next(iter(self.freeze_worklist))
        self.freeze_worklist.discard(u)
        self.simplify_worklist.add(u)
        self.freeze_moves(u)

    def freeze_moves(self, u: IGNode):
        """
        FreezeMoves(u):
        对 NodeMoves(u) 中的 move m:
          - 将 m 从 activeMoves/worklistMoves 移到 frozenMoves
          - 对 move 的另一个节点 v，如果 nodeMoves(v) 为空且 degree[v] < K，则把 v 加入 simplifyWorklist
        """
        for m in list(self.ig.node_moves(u, self.active_moves, self.worklist_moves)):
            if m in self.active_moves:
                self.active_moves.discard(m)
            if m in self.worklist_moves:
                self.worklist_moves.discard(m)
            self.frozen_moves.add(m)
            
            # 找到move的另一个节点
            other = None
            if m.src_node == u:
                other = m.dst_node
            else:
                other = m.src_node
            if other is None:
                continue
                
            # 使用有效度数进行判断
            effective_degree = self.calculate_effective_degree(other)
            if (len(self.ig.node_moves(other, self.active_moves, self.worklist_moves)) == 0) and (effective_degree < self.K):
                if other in self.freeze_worklist:
                    self.freeze_worklist.discard(other)
                self.simplify_worklist.add(other)

    # -------------------------
    # SelectSpill
    # -------------------------
    def select_spill(self):
        """
        Select a node from spillWorklist to potentially spill.
        论文建议避免选择 tiny live ranges (from previous fetches); 这里我们用简单启发式：
        选择 degree 最大的节点（经常效果不错）。
        """
        # choose node with maximal degree (not precolored)
        candidate = None
        maxdeg = -1
        for n in self.spill_worklist:
            if not n.precolored and n.degree() > maxdeg:
                candidate = n
                maxdeg = n.degree()
        if candidate is None:
            # fallback pick arbitrary
            candidate = next(iter(self.spill_worklist))
        self.spill_worklist.discard(candidate)
        self.simplify_worklist.add(candidate)
        self.freeze_moves(candidate)

    # -------------------------
    # AssignColors
    # -------------------------
    def assign_colors(self):
        """
        对应论文 AssignColors() 的伪代码:
        procedure AssignColors()
            # 预备集合
            coloredNodes := {}        # 已被分配颜色的节点（在本过程填充）
            spilledNodes := {}        # 无可用颜色，标记为溢出的节点

            # 处理 select stack（SelectStack 存放节点 n）
            while select_stack not empty:
                let n = pop(select_stack)

                # okColors := {0, ..., K-1}
                okColors := set(0..K-1)

                # 对于 n 的每个邻居 w：
                # 如果 GetAlias(w) ∈ (coloredNodes ∪ precolored) 则移除其颜色
                for w in ig.adjacent(n):
                    alias_w := ig.get_alias(w)
                    if alias_w ∈ coloredNodes or alias_w ∈ precolored:
                        okColors := okColors \ { color[alias_w] }

                if okColors = {} then
                    spilledNodes := spilledNodes ∪ {n}
                else
                    coloredNodes := coloredNodes ∪ {n}
                    choose any c ∈ okColors
                    color[n] := c

            # 最后：把所有 coalesced 节点的颜色设为其 alias 的颜色
            for n in coalescedNodes:
                color[n] := color[ getAlias(n) ]

        说明（实现细节）：
        - 在我们的实现中，select_stack 存放的是 IG 的 node 对象（不是 index）。
        - ig.adjacent(n) 返回与节点 n 相邻的节点（node 对象或 node-ids，下面处理做兼容）。
        - ig.get_alias(w) 返回 w 的 alias（node 对象）。
        - precolored 节点：如果 IG 提供 precolored_nodes()，优先使用；否则以 node.index < 0 作为预着色寄存器（你的 Reg class 使用负 index 的约定）。
        """

        # --- 初始化 ---
        self.colored_nodes = set()
        self.spilled_nodes = set()

        # --- 建立 precolored 集合（兼容多种 IG 实现） ---
        precolored_nodes = set()
        try:
            # 如果 InterferenceGraph 提供了一个方法来列出 precolored 节点，优先使用
            if hasattr(self.ig, "precolored_nodes") and callable(getattr(self.ig, "precolored_nodes")):
                precolored_nodes = set(self.ig.precolored_nodes())
            else:
                # 否则，按照约定：Reg 的 index < 0 => 视作 precolored
                # ig.all_node_indices() 返回所有节点索引（兼容你的实现）
                if hasattr(self.ig, "all_node_indices"):
                    for idx in self.ig.all_node_indices():
                        if isinstance(idx, int) and idx < 0:
                            node = self.ig.get_node(idx)
                            if node is not None:
                                precolored_nodes.add(node)
        except Exception:
            # 任何异常都忽略，继续以空 precolored_nodes 为准
            precolored_nodes = set()

        # --- 主循环：从 select_stack/pop 节点并选择颜色 ---
        while len(self.select_stack) > 0:
            n = self.select_stack.pop()

            # okColors 初始为所有颜色
            ok_colors = set(range(self.K))

            # 遍历邻居，移除被着色的（或预着色的）邻居使用的颜色
            # 注意：ig.adjacent(n) 可能返回 node 对象列表或 index 列表；兼容处理
            neighbors = []
            try:
                neighbors = list(self.ig.adjacent(n))
            except Exception:
                # 尝试用索引接口（如果 ig.adjacent 返回索引）
                try:
                    neighbors = [self.ig.get_node(i) for i in self.ig.adjacent(n)]
                except Exception:
                    neighbors = []

            for w in neighbors:
                if w is None:
                    continue
                alias_w = None
                try:
                    alias_w = self.ig.get_alias(w)
                except Exception:
                    # 若 get_alias 接口不可用或失败，直接把 w 当 alias_w
                    alias_w = w

                if alias_w is None:
                    continue

                # 论文：只在 alias_w ∈ (coloredNodes ∪ precolored) 时才将其颜色移除
                # 实现上：检查 alias_w 是否已着色或是预着色节点
                ali_color = getattr(alias_w, "color", None)
                if (alias_w in self.colored_nodes) or (alias_w in precolored_nodes):
                    if ali_color is not None:
                        if ali_color in ok_colors:
                            ok_colors.discard(ali_color)
                    # 如果没有 color 属性（unlikely），则无法从 ok_colors 中移除具体值

            # 选择颜色或标记 spill
            if len(ok_colors) == 0:
                self.spilled_nodes.add(n)
            else:
                # 选择任意一个可用颜色（这里取最小编号）
                chosen = min(ok_colors)
                n.color = chosen
                self.colored_nodes.add(n)

        # --- 为 coalesced nodes 设颜色（按论文最后一步） ---
        # 按论文：color[n] := color[GetAlias(n)]
        for n in list(self.coalesced_nodes):
            try:
                alias = self.ig.get_alias(n)
            except Exception:
                alias = None

            if alias is not None and getattr(alias, "color", None) is not None:
                n.color = alias.color
                self.colored_nodes.add(n)
            else:
                # 如果 alias 没有颜色（极少见/表示之前发生了 spill），把 coalesced 节点视为 spilled
                self.spilled_nodes.add(n)

    # -------------------------
    # emit_colored_code
    # -------------------------
    def emit_colored_code(self, graph: CFG, info: SubroutineInfo):
        """
        在 IRC (Iterated Register Coloring) 成功（即没有溢出 spill）时：
        - 将已经计算出的颜色映射到物理寄存器
        - 输出完整的 RISC-V 汇编代码

        参数:
            graph: CFG 对象，表示当前函数的控制流图
            info: SubroutineInfo 对象，包含函数参数数目等信息

        处理流程：
        1. 将颜色映射到物理寄存器
        2. 为每个临时变量 temp 建立颜色->物理寄存器映射
        3. 创建子汇编器 subEmitter 并输出函数 prologue
        4. 将函数参数绑定到物理参数寄存器
        5. 遍历 CFG 的基本块和指令，生成每条 TAC 指令对应的 RISC-V 指令
        6. 输出函数 epilogue
        """
        DEBUG_EMIT = False

        # ---- 1. 映射颜色到物理寄存器 ----
        alloc_regs = self.emitter.allocatableRegs
        color2reg = {c: alloc_regs[c] for c in range(self.K)}

        # ---- 2. temp.index -> Reg 映射 ----
        temp2reg: Dict[int, Reg] = {}
        for idx in self.ig.all_node_indices():
            node = self.ig.get_node(idx)
            if node is not None and node.color is not None:
                temp2reg[idx] = color2reg[node.color]

        if DEBUG_EMIT:
            print("[DEBUG emit_colored_code] color mapping (temp -> reg) (no reg.temp prefill):")
            for tidx, preg in temp2reg.items():
                print(f"  temp {tidx} -> {preg} (temp_field={getattr(preg,'temp',None)}, occupied={getattr(preg,'occupied',False)})")

        # ---- 3. subEmitter / state init ----
        subEmitter = RiscvSubroutineEmitter(self.emitter, info)
        self.functionParams = []
        self.callerSavedRegs = {}

        # ---- 4. 函数入参：只为 argregs 初始化 temp（因为立即 emitStoreToStack）
        for index in range(min(info.numArgs, self.maxNumParams)):
            param_temp_idx = index
            if param_temp_idx in temp2reg:
                # 参数被分配到了某个寄存器，生成转移指令
                target_reg = temp2reg[param_temp_idx]
                source_reg = Riscv.ArgRegs[index]
                
                # 如果目标寄存器不是参数寄存器，生成move指令
                if target_reg != source_reg:
                    subEmitter.emitReg(target_reg, source_reg)
                    target_reg.temp = Temp(param_temp_idx)
                    target_reg.occupied = True
                else:
                    # 如果分配的就是参数寄存器，直接标记占用
                    source_reg.temp = Temp(param_temp_idx)
                    source_reg.occupied = True
                    
                # 保存参数到栈（为了函数调用时的保护）
                subEmitter.emitStoreToStack(target_reg)

        def debug_print_regs():
            if not DEBUG_EMIT:
                return
            try:
                regs = self.emitter.allocatableRegs + [Riscv.A0, Riscv.A1, Riscv.A2, Riscv.A3, Riscv.A4, Riscv.A5, Riscv.A6, Riscv.A7]
                print("[DEBUG emit_colored_code] reg states:")
                for r in regs:
                    t = getattr(r, "temp", None)
                    print(f"  {r}: temp={getattr(t,'index',None)} occupied={getattr(r,'occupied',False)}")
            except Exception:
                pass

        # ---- 5. 遍历 CFG emit ----
        for (bb_index, bb) in enumerate(graph.iterator()):
            if bb.label is not None:
                subEmitter.emitLabel(bb.label)
            if not graph.reachable(bb_index):
                continue

            for loc in bb.allSeq():
                instr = loc.instr
                live_here = getattr(loc, "liveIn", set())
                if DEBUG_EMIT:
                    print(f"[DEBUG emit_colored_code] bb={bb_index} loc_instr={instr} liveIn={live_here}")
                    debug_print_regs()

                # map srcs/dsts -> physical regs or immeds
                srcRegs = []
                dstRegs = []
                for s in instr.srcs:
                    if isinstance(s, Temp) and s.index >= 0:
                        r = temp2reg.get(s.index, None)
                        if r is None:
                            raise RuntimeError(f"Temp {s.index} has no register mapping when emitting srcRegs for instr {instr}")
                        srcRegs.append(r)
                    else:
                        srcRegs.append(s)
                for d in instr.dsts:
                    if isinstance(d, Temp) and d.index >= 0:
                        r = temp2reg.get(d.index, None)
                        if r is None:
                            raise RuntimeError(f"Temp {d.index} has no register mapping when emitting dstRegs for instr {instr}")
                        dstRegs.append(r)
                    else:
                        dstRegs.append(d)

                # PARAM special-case
                if getattr(instr, "kind", None) == InstrKind.PARAM:
                    cur_count = len(self.functionParams)
                    if cur_count < self.maxNumParams:
                        targ = Riscv.ArgRegs[cur_count]
                        targ_temp = getattr(targ, "temp", None)
                        if (targ_temp is not None) and (getattr(targ_temp, "index", None) in live_here):
                            if DEBUG_EMIT:
                                print(f"[DEBUG emit_colored_code] saving argreg {targ} (temp {targ_temp.index}) because live")
                            subEmitter.emitStoreToStack(targ)
                            self.callerSavedRegs[targ] = targ_temp
                        subEmitter.emitReg(targ, srcRegs[0])
                        if isinstance(instr.srcs[0], Temp):
                            # now targ contains that temp
                            targ.temp = instr.srcs[0]
                        targ.occupied = True
                    self.functionParams.append(instr.srcs[0])
                    continue

                # CALL special-case (save caller-saved that are live, write extra params, emit call, restore)
                if getattr(instr, "kind", None) == InstrKind.CALL:
                    # save caller-saved that have temps live after the call
                    for reg in Riscv.CallerSaved:
                        reg_temp = getattr(reg, "temp", None)
                        if (reg_temp is not None) and (getattr(reg_temp, "index", None) in live_here):
                            if DEBUG_EMIT:
                                print(f"[DEBUG emit_colored_code] saving caller-saved {reg} (temp {reg_temp.index}) at call site")
                            subEmitter.emitStoreToStack(reg)
                            self.callerSavedRegs[reg] = reg_temp

                    # extra params -> stack
                    if len(self.functionParams) > self.maxNumParams:
                        for (i, temp) in enumerate(self.functionParams[self.maxNumParams:][::-1]):
                            subEmitter.emitStoreParamToStack(temp, i)
                        subEmitter.emitAsm(instr.toNative(dstRegs, srcRegs))
                        subEmitter.emitRestoreStackPointer(4 * (len(self.functionParams) - self.maxNumParams))
                    else:
                        subEmitter.emitAsm(instr.toNative(dstRegs, srcRegs))

                    # **CRITICAL FIX**: If CALL has dst temps (call returning into temps), update regs
                    # Some CALL implementations use a0 as return; others may have explicit dsts.
                    # Update mapping for any instr.dsts that are temps.
                    for (i, d) in enumerate(instr.dsts):
                        if isinstance(d, Temp) and d.index >= 0:
                            preg = dstRegs[i]
                            preg.temp = d
                            preg.occupied = True
                            if DEBUG_EMIT:
                                print(f"[DEBUG emit_colored_code] after CALL set {preg}.temp = {d.index}")

                    # clear params
                    self.functionParams = []

                    # restore caller-saved values (and set reg.temp)
                    for reg, temp in list(self.callerSavedRegs.items()):
                        if reg != Riscv.A0:
                            if temp is not None:
                                if DEBUG_EMIT:
                                    print(f"[DEBUG emit_colored_code] restoring caller-saved {reg} from temp {temp.index}")
                                subEmitter.emitLoadFromStack(reg, temp)
                                reg.temp = temp
                                reg.occupied = True
                    self.callerSavedRegs = {}
                    continue

                # Normal instruction: set dstRegs' .temp before emitting (we already did in previous iteration sometimes)
                for (i, d) in enumerate(instr.dsts):
                    if isinstance(d, Temp) and d.index >= 0:
                        preg = dstRegs[i]
                        preg.temp = d
                        preg.occupied = True

                native = instr.toNative(dstRegs, srcRegs)
                if not isinstance(native, (BackendInstr, str)):
                    raise RuntimeError("emit_colored_code: native is not BackendInstr or str")
                subEmitter.emitAsm(native)

            # terminator processing (same as body logic but uses last_loc.liveIn)
            if (not bb.isEmpty()) and (bb.kind is not BlockKind.CONTINUOUS):
                last_loc = bb.locs[-1]
                live_here = getattr(last_loc, "liveIn", set())
                instr = last_loc.instr

                srcRegs = []
                dstRegs = []
                for s in instr.srcs:
                    if isinstance(s, Temp) and s.index >= 0:
                        r = temp2reg.get(s.index, None)
                        if r is None:
                            raise RuntimeError(f"Spill/No color for temp {s.index} when emitting terminator")
                        srcRegs.append(r)
                    else:
                        srcRegs.append(s)
                for d in instr.dsts:
                    if isinstance(d, Temp) and d.index >= 0:
                        r = temp2reg.get(d.index, None)
                        if r is None:
                            raise RuntimeError(f"Spill/No color for temp {d.index} when emitting terminator")
                        dstRegs.append(r)
                    else:
                        dstRegs.append(d)

                if getattr(instr, "kind", None) == InstrKind.PARAM:
                    cur_count = len(self.functionParams)
                    if cur_count < self.maxNumParams:
                        targ = Riscv.ArgRegs[cur_count]
                        targ_temp = getattr(targ, "temp", None)
                        if (targ_temp is not None) and (getattr(targ_temp, "index", None) in live_here):
                            if DEBUG_EMIT:
                                print(f"[DEBUG emit_colored_code] saving argreg {targ} (temp {targ_temp.index}) at terminator")
                            subEmitter.emitStoreToStack(targ)
                            self.callerSavedRegs[targ] = targ_temp
                        subEmitter.emitReg(targ, srcRegs[0])
                        if isinstance(instr.srcs[0], Temp):
                            targ.temp = instr.srcs[0]
                        targ.occupied = True
                    self.functionParams.append(instr.srcs[0])
                    continue

                if getattr(instr, "kind", None) == InstrKind.CALL:
                    for reg in Riscv.CallerSaved:
                        reg_temp = getattr(reg, "temp", None)
                        if (reg_temp is not None) and (getattr(reg_temp, "index", None) in live_here):
                            if DEBUG_EMIT:
                                print(f"[DEBUG emit_colored_code] saving caller-saved {reg} (temp {reg_temp.index}) at terminator call")
                            subEmitter.emitStoreToStack(reg)
                            self.callerSavedRegs[reg] = reg_temp

                    if len(self.functionParams) > self.maxNumParams:
                        for (i, temp) in enumerate(self.functionParams[self.maxNumParams:][::-1]):
                            subEmitter.emitStoreParamToStack(temp, i)
                        subEmitter.emitAsm(instr.toNative(dstRegs, srcRegs))
                        subEmitter.emitRestoreStackPointer(4 * (len(self.functionParams) - self.maxNumParams))
                    else:
                        subEmitter.emitAsm(instr.toNative(dstRegs, srcRegs))

                    # CRITICAL: set dst regs if any (same as above)
                    for (i, d) in enumerate(instr.dsts):
                        if isinstance(d, Temp) and d.index >= 0:
                            preg = dstRegs[i]
                            preg.temp = d
                            preg.occupied = True
                            if DEBUG_EMIT:
                                print(f"[DEBUG emit_colored_code] after CALL(terminator) set {preg}.temp = {d.index}")

                    self.functionParams = []
                    for reg, temp in list(self.callerSavedRegs.items()):
                        if reg != Riscv.A0:
                            if temp is not None:
                                subEmitter.emitLoadFromStack(reg, temp)
                                reg.temp = temp
                                reg.occupied = True
                    self.callerSavedRegs = {}
                    continue

                if getattr(instr, "kind", None) in (InstrKind.JMP, InstrKind.COND_JMP, InstrKind.RET):
                    native = instr.toNative(dstRegs, srcRegs)
                    subEmitter.emitAsm(native)
                else:
                    if DEBUG_EMIT:
                        print(f"[WARN emit_colored_code] last_loc is not a terminator (kind={getattr(instr,'kind',None)}). Skipping emit here.")

        # ---- 6. epilogue ----
        subEmitter.emitFunc()


    # -------------------------
    # 兼容性方法：绑定 / 解绑定 Temp <-> Reg
    # -------------------------
    def bind(self, temp: Temp, reg: Reg) -> None:
        """
        把给定的临时变量 temp 绑定到物理寄存器 reg 上。
        语义：
          - reg.used = True (表示曾用过)
          - reg.occupied = True (当前被占用)
          - reg.temp = temp  (记录占用该寄存器的 temp)
          - self.bindings[temp.index] = reg (反向映射)
        这个函数与早期简单分配器的 bind 语义一致，emit_* 的实现都依赖于 reg.temp 非 None。
        """
        reg.used = True
        reg.occupied = True
        reg.temp = temp
        self.bindings[temp.index] = reg

    def unbind(self, temp: Temp) -> None:
        """
        解除 temp 的绑定（如果存在）。
        语义：
          - 找到之前绑定的 reg（若存在），把 reg.occupied 清 False，reg.temp 设 None
          - 从 self.bindings 中移除映射
        """
        if temp is None:
            return
        idx = getattr(temp, "index", None)
        if idx is None:
            return
        if idx in self.bindings:
            reg = self.bindings.pop(idx)
            # 安全检查
            try:
                reg.occupied = False
                reg.temp = None
            except Exception:
                # 如果 reg 对象结构意外，静默保护但尽量不要吞掉实际错误
                pass

    # -------------------------
    # rewrite_program (paper's RewriteProgram)
    # -------------------------
    def rewrite_program(self):
        """
        完整实现论文的 RewriteProgram(spilledNodes)：
        对每个 v ∈ spilledNodes:
         - 为 v 分配栈槽 (self.spilled_temps_info[v.temp_index] = new_slot)
         - 对函数的每个定义 def(v): 将定义改为定义新的临时 vi，插入 STORE vi -> slot
         - 对函数的每个使用 use(v): 在使用前插入 LOAD vj <- slot, 替换原使用为 vj
         - 新产生的 temp vi / vj 会被收集到 newTemps，之后 initial 集合中应包含它们（Main 将重新 Build）

        在实现上需要注意：
        - 需要在 func（TACFunc）上操作 instrSeq：在 asm.py 中我们已把 TACFunc 作为 accept 的第三参数传入
        - 需要使用 func.tempUsed 来生成 fresh temps（等价于 TACFuncEmitter.freshTemp）
        - 我们在这里插入的 LOAD/STORE TACInstr （LoadFromStack / StoreToStack）应当在 tacinstr.py 中定义，并在 RiscvAsmEmitter 中被识别
        """
        # require self.func to be set
        if self.func is None:
            raise RuntimeError("rewrite_program needs TACFunc passed to accept()")

        func = self.func

        # spilled_nodes is set of IGNode; we use their temp_index
        spilled_temp_indices = set(n.temp_index for n in self.spilled_nodes)

        # allocate stack slot for each spilled temp (we allocate offsets relative to SP; positive offsets)
        # We'll append slots at the end of current local area; assume info.size keeps track of local arrays size etc.
        # We'll store as negative offsets from SP in RiscvSubroutineEmitter later (it expects absolute integer offsets)
        # Here we use info.size as base: new_slot_offset = info.size + current_increment
        slot_base = getattr(self.info, "size", 0)
        # Choose slot numbering: we will use incremental offsets slot_base + 4*i
        slot_map = {}
        i = 0
        for t in spilled_temp_indices:
            slot_map[t] = slot_base + 4 * i
            i += 1
        # update info.size to include new spilled slots
        self.info.size = slot_base + 4 * i

        # record in spilled_temps_info
        for t, offset in slot_map.items():
            self.spilled_temps_info[t] = offset

        # Now rewrite TAC instructions in func.instrSeq
        new_instr_seq = []
        # helper to create fresh temp
        def fresh_temp():
            new_id = func.tempUsed
            func.tempUsed += 1
            return Temp(new_id)

        # We'll scan each instruction and:
        # - For each use of spilled temp t, insert a load to a fresh temp vj before the instruction,
        #   and replace uses of t in the instruction with vj.
        # - For each def of spilled temp t, replace def by new temp vi, and after instruction insert store of vi to slot.
        #
        # Note: we must be careful to handle instructions that both use and define same spilled temp.
        # The paper suggests creating fresh temps per use/def; we follow that.
        from utils.tac.tacinstr import LoadImm4  # ensure import exists
        # TODO: We need LoadFromStack / StoreToStack classes. If they don't exist, we should create them in tacinstr.py.
        from utils.tac.tacinstr import LoadFromStack, StoreToStack
        # iterate original instr seq
        for instr in func.instrSeq:
            # create list of replaced temps for reads and writes
            # map original spilled temp idx -> new temp used in this instruction (for uses), similarly for defs
            use_replacements: Dict[int, Temp] = {}
            def_replacements: Dict[int, Temp] = {}

            # 1) handle uses: for each src temp that is spilled, create new temp, insert LoadFromStack(newTemp, slot), substitute
            new_pre_instructions = []
            for i_src, src in enumerate(instr.srcs):
                if isinstance(src, Temp) and src.index in spilled_temp_indices:
                    new_v = fresh_temp()
                    slot = self.spilled_temps_info[src.index]
                    # insert load: new_v = LOAD_STACK slot
                    load_instr = LoadFromStack(new_v, slot)
                    new_pre_instructions.append(load_instr)
                    use_replacements[src.index] = new_v

            # apply use replacements to instr copy
            # To avoid mutating original instr objects (they may be reused), we will fabricate a shallow copy / or construct a new TACInstr
            # But TACInstr classes don't have canonical copy; easiest approach: mutate original instr's srcs/dsts temporarily
            # However safer is to construct a new instruction of same class - but that requires introspection per class.
            # Simpler pragmatic approach: modify instr.srcs/dsts in-place for our new_instr_seq, but restore original after pushing.
            old_srcs = instr.srcs.copy()
            old_dsts = instr.dsts.copy()

            # replace sources
            for idx_s, s in enumerate(instr.srcs):
                if isinstance(s, Temp) and s.index in use_replacements:
                    instr.srcs[idx_s] = use_replacements[s.index]

            # 2) handle defs: for each dst temp that is spilled, create new temp vi, substitute dst, and plan to append StoreToStack after instr
            new_post_instructions = []
            for i_dst, d in enumerate(instr.dsts):
                if isinstance(d, Temp) and d.index in spilled_temp_indices:
                    new_v = fresh_temp()
                    def_replacements[d.index] = new_v
                    instr.dsts[i_dst] = new_v
                    slot = self.spilled_temps_info[d.index]
                    store_instr = StoreToStack(new_v, slot)
                    new_post_instructions.append(store_instr)

            # append pre-loads, then modified instr, then post-stores
            for pre in new_pre_instructions:
                new_instr_seq.append(pre)
            new_instr_seq.append(instr)
            for post in new_post_instructions:
                new_instr_seq.append(post)

            # restore instr original srcs/dsts to avoid polluting other code (important)
            instr.srcs = old_srcs
            instr.dsts = old_dsts

        # after rewrite, replace func.instrSeq with new_instr_seq
        func.instrSeq = new_instr_seq

        # Done. The new temporaries are implicitly in func.tempUsed; Main loop will call emitter.selectInstr(func)
        # and rebuild CFG/Liveness based on updated instrSeq.

    # -------------------------
    # compatibility methods: localAlloc / allocForLoc / allocRegFor
    # -------------------------
    # 因为在 IRC 成功的分配路径我们走 emit_colored_code，而 rewrite 路径会触发新的构建，
    # 这些旧的 per-loc 分配函数仅在某些回退路径被使用；为了兼容旧接口我们仍提供实现：
    def localAlloc(self, bb: BasicBlock, subEmitter: RiscvSubroutineEmitter):
        """
        兼容性实现：将每个 basic block 的指令直接用 emit_colored_code 的映射方式输出。
        这里我们直接调用 emit_colored_code 在全局层面处理，因此本函数可以作为占位。
        """
        # 简单占位：nothing to do here when using IRC emit_colored_code
        pass

    def allocForLoc(self, loc: Loc, subEmitter: RiscvSubroutineEmitter):
        """
        占位：在 IRC 路径下不使用此函数；保留以保证接口兼容。
        """
        raise NotImplementedError("allocForLoc not used in IRC path. Use emit_colored_code instead.")

    def allocRegFor(self, temp: Temp, isRead: bool, live: set[int], subEmitter: RiscvSubroutineEmitter):
        """
        占位。如果需要实现与旧启发式策略等价的行为，可以在此实现。
        由于 IRC 的输出在 assign_colors 成功后走 emit_colored_code，这个函数通常不会被调用。
        """
        raise NotImplementedError("allocRegFor not used in IRC path. Use emit_colored_code instead.")


    def dump_current_tac(self, tag: Optional[str] = None) -> None:
        """
        将当前 self.func 的 TAC 打印到 stdout，带可选 tag（例如 'before_rewrite'）。
        方便在终端观察当前 TAC 状态。
        """
        if self.func is None:
            print("[IRC DEBUG] No TACFunc available to dump.")
            return

        header = f"[IRC TAC DUMP] func={getattr(self.func.entry,'name',repr(self.func.entry))}"
        if tag:
            header += f" tag={tag}"
        header += f" tempUsed={self.func.tempUsed}"
        print("=" * 80)
        print(header)
        print("-" * 80)
        # Use TACFunc.printTo() if available (it prints nicely), else fallback to iterating instrSeq
        try:
            # TACFunc.printTo prints to stdout already
            self.func.printTo()
        except Exception:
            try:
                for instr in getattr(self.func, "instrSeq", []):
                    print(str(instr))
            except Exception:
                print("[IRC DEBUG] Failed to pretty print TAC; instrSeq may be malformed.")
        print("=" * 80)
        print("")