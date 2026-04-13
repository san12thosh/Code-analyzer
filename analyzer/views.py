import ast
import os
import uuid
import glob
import sys
import traceback
import multiprocessing
from django.shortcuts import render
from django.conf import settings
from django.http import HttpResponse, FileResponse
from graphviz import Digraph
import numpy as np
import pandas as pd
import time
import requests
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from django.http import FileResponse
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import io
from reportlab.platypus import Preformatted



# ---------------- Helpers ----------------
def to_source(node):
    try:
        return ast.unparse(node)
    except Exception:
        return getattr(node, "id", getattr(node, "name", type(node).__name__))


def create_stmt_node(dot, func_name, node, prefix="stmt"):
    text = ""
    if isinstance(node, ast.Assign):
        targets = ", ".join([to_source(t) for t in node.targets])
        value = to_source(node.value) if node.value is not None else ""
        text = f"{targets} = {value}"
    elif isinstance(node, ast.AugAssign):
        text = f"{to_source(node.target)} {type(node.op).__name__}= {to_source(node.value)}"
    elif isinstance(node, ast.Return):
        text = f"return {to_source(node.value) if node.value is not None else ''}".strip()
    elif isinstance(node, ast.Expr):
        text = to_source(node.value)
    else:
        text = to_source(node)

    node_id = f"{prefix}_{func_name}_{getattr(node, 'lineno', uuid.uuid4().hex)}_{uuid.uuid4().hex[:6]}"
    dot.node(node_id, label=text, shape="box", style="rounded,filled", fillcolor="white")
    return node_id


def traverse_body(dot, func_name, body, last):
    if not body:
        return None
    current_last = last
    for node in body:
        if isinstance(node, ast.If):
            cond_text = to_source(node.test)
            if_id = f"if_{func_name}_{node.lineno}_{uuid.uuid4().hex[:6]}"
            dot.node(if_id, f"If: {cond_text}", shape="diamond", style="filled", fillcolor="#fff2f0")
            dot.edge(current_last, if_id)
            true_last = traverse_body(dot, func_name, node.body, if_id)
            if true_last:
                dot.edge(if_id, true_last, label="Yes", arrowhead="vee")
            else:
                noop = f"noop_iftrue_{func_name}_{node.lineno}_{uuid.uuid4().hex[:6]}"
                dot.node(noop, "(empty)", shape="note")
                dot.edge(if_id, noop, label="Yes")
                true_last = noop
            false_last = traverse_body(dot, func_name, node.orelse, if_id)
            if false_last:
                dot.edge(if_id, false_last, label="No", arrowhead="vee")
            else:
                noop2 = f"noop_iffalse_{func_name}_{node.lineno}_{uuid.uuid4().hex[:6]}"
                dot.node(noop2, "(empty)", shape="note")
                dot.edge(if_id, noop2, label="No")
                false_last = noop2
            join = f"join_{func_name}_{node.lineno}_{uuid.uuid4().hex[:6]}"
            dot.node(join, "(join)", shape="circle")
            dot.edge(true_last, join)
            dot.edge(false_last, join)
            current_last = join

        elif isinstance(node, ast.While):
            cond = to_source(node.test)
            while_id = f"while_{func_name}_{node.lineno}_{uuid.uuid4().hex[:6]}"
            dot.node(while_id, f"While: {cond}", shape="diamond", style="filled", fillcolor="#fff7e6")
            dot.edge(current_last, while_id)
            true_last = traverse_body(dot, func_name, node.body, while_id)
            if true_last:
                dot.edge(while_id, true_last, label="Yes", arrowhead="vee")
                dot.edge(true_last, while_id, style="dashed", label="loop", arrowhead="vee")
            else:
                noop = f"noop_while_{func_name}_{node.lineno}_{uuid.uuid4().hex[:6]}"
                dot.node(noop, "(empty)", shape="note")
                dot.edge(while_id, noop, label="Yes")
                dot.edge(noop, while_id, style="dashed", label="loop")
            false_last = traverse_body(dot, func_name, node.orelse, while_id)
            if false_last:
                dot.edge(while_id, false_last, label="No", arrowhead="vee")
                current_last = false_last
            else:
                current_last = while_id

        elif isinstance(node, ast.For):
            target = to_source(node.target)
            iterator = to_source(node.iter)
            for_id = f"for_{func_name}_{node.lineno}_{uuid.uuid4().hex[:6]}"
            dot.node(for_id, f"For {target} in {iterator}", shape="diamond", style="filled", fillcolor="#ecf9ff")
            dot.edge(current_last, for_id)
            iter_last = traverse_body(dot, func_name, node.body, for_id)
            if iter_last:
                dot.edge(for_id, iter_last, label="Iter", arrowhead="vee")
                dot.edge(iter_last, for_id, style="dashed", label="loop", arrowhead="vee")
            else:
                noop = f"noop_for_{func_name}_{node.lineno}_{uuid.uuid4().hex[:6]}"
                dot.node(noop, "(empty)", shape="note")
                dot.edge(for_id, noop, label="Iter")
                dot.edge(noop, for_id, style="dashed", label="loop")
            done = traverse_body(dot, func_name, node.orelse, for_id)
            if done:
                dot.edge(for_id, done, label="Done", arrowhead="vee")
                current_last = done
            else:
                current_last = for_id

        elif isinstance(node, ast.Return):
            node_id = create_stmt_node(dot, func_name, node, prefix="return")
            dot.edge(current_last, node_id)
            current_last = node_id

        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)):
            node_id = create_stmt_node(dot, func_name, node, prefix="stmt")
            dot.edge(current_last, node_id)
            current_last = node_id

        elif isinstance(node, ast.FunctionDef):
            inner = f"inner_{node.name}_{node.lineno}_{uuid.uuid4().hex[:6]}"
            dot.node(inner, f"def {node.name}()", shape="oval", style="filled", fillcolor="#f0f9ff")
            dot.edge(current_last, inner)
            current_last = inner

        else:
            node_id = create_stmt_node(dot, func_name, node, prefix="other")
            dot.edge(current_last, node_id)
            current_last = node_id

    return current_last


# ---------------- Flowchart generator ----------------
def generate_combined_flowchart(tree, filename_base):
    dot = Digraph(name="CombinedFlow", format="svg", engine="dot")
    dot.attr(rankdir="TB", splines="ortho", nodesep="0.25", ranksep="0.6", concentrate="false")
    dot.attr("node", shape="box", style="rounded,filled", fillcolor="white", fontname="Helvetica", fontsize="10")
    dot.attr("edge", fontname="Helvetica", fontsize="9", arrowhead="vee")

    for func in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
        start_id = f"start_{func.name}_{uuid.uuid4().hex[:6]}"
        dot.node(start_id, f"Start {func.name}()", shape="oval", style="filled", fillcolor="#d0e8ff")
        last = traverse_body(dot, func.name, func.body, start_id)
        if not last:
            last = start_id
        end_id = f"end_{func.name}_{uuid.uuid4().hex[:6]}"
        dot.node(end_id, f"End {func.name}()", shape="oval", style="filled", fillcolor="#d0e8ff")
        dot.edge(last, end_id, arrowhead="normal")

    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
    unique_name = f"{filename_base}_{uuid.uuid4().hex}"
    output_path = os.path.join(settings.MEDIA_ROOT, unique_name)

    dot_path = output_path + ".dot"
    try:
        with open(dot_path, "w", encoding="utf-8") as f:
            f.write(dot.source)
    except Exception as e:
        print("Warning: couldn't write dot file:", e)

    try:
        dot.render(output_path, format="svg", cleanup=True)
        svg_name = unique_name + ".svg"
        svg_media_url = os.path.join(settings.MEDIA_URL, svg_name).replace("\\", "/")
        return {"ok": True, "svg": svg_media_url, "dot": os.path.join(settings.MEDIA_URL, unique_name + ".dot").replace("\\", "/")}
    except Exception as e:
        return {"ok": False, "error": str(e), "dot": os.path.join(settings.MEDIA_URL, unique_name + ".dot").replace("\\", "/")}


# ---------------- Debug endpoints ----------------
def flowchart_dot_preview(request):
    pattern = os.path.join(settings.MEDIA_ROOT, f"combined_flowchart_*.dot")
    files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not files:
        return HttpResponse("No .dot file found.", status=404)
    with open(files[0], "r", encoding="utf-8") as f:
        return HttpResponse(f"<pre>{f.read()}</pre>", content_type="text/html")


def flowchart_svg_serve(request):
    pattern = os.path.join(settings.MEDIA_ROOT, f"combined_flowchart_*.svg")
    files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not files:
        return flowchart_dot_preview(request)
    return FileResponse(open(files[0], "rb"), content_type="image/svg+xml")


# ---------------- Analyze code ----------------
def analyze_code_structure(code: str):
    try:
        tree = ast.parse(code)
        functions = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        calls = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        loops = [type(node).__name__ for node in ast.walk(tree) if isinstance(node, (ast.For, ast.While))]
        conditionals = [type(node).__name__ for node in ast.walk(tree) if isinstance(node, ast.If)]
        return {"functions": functions, "loops": loops, "conditionals": conditionals, "calls": calls, "error": None}
    except SyntaxError as e:
        return {"error": str(e)}


# ---------------- Run user code safely with profiling ----------------
def run_user_code(code, queue):
    try:
        import io, sys, traceback, time, tracemalloc

        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()

        # Start profiling
        tracemalloc.start()
        start_time = time.time()

        # Inject __name__ so main block runs
        exec_globals = {"__name__": "__main__"}
        exec(code, exec_globals)

        # End profiling
        end_time = time.time()
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sys.stdout = old_stdout
        queue.put({
            "output": buffer.getvalue(),
            "error": None,
            "time_taken": end_time - start_time,
            "memory_peak_kb": peak_mem / 1024,
            "memory_current_kb": current_mem / 1024
        })
    except Exception:
        sys.stdout = sys.__stdout__
        queue.put({"output": "", "error": traceback.format_exc()})


# ---------------- Main view ----------------
def code_analyzer(request):
    output = None
    code_text = ""
    if request.method == "POST":
        code_text = request.POST.get("code", "")

        # 1. Syntax check first
        try:
            tree = ast.parse(code_text)
        except Exception as e:
            output = {"error": f"Syntax Error: {e}"}
            return render(request, "code_form.html", {"output": output, "code": code_text})

        # 2. Run code in multiprocessing without restrictions
        queue = multiprocessing.Queue()
        p = multiprocessing.Process(target=run_user_code, args=(code_text, queue))
        p.start()
        p.join(10)  # Timeout 10 seconds
        if p.is_alive():
            p.terminate()
            output = {"error": "Execution timed out!"}
            return render(request, "code_form.html", {"output": output, "code": code_text})

        result = queue.get()
        if result["error"]:
            output = {"error": result["error"]}
            return render(request, "code_form.html", {"output": output, "code": code_text})

        # 3. Analyze AST
        output = analyze_code_structure(code_text)
        output["execution_output"] = result["output"]

        # 4. Add profiling info
        output["time_taken"] = result.get("time_taken")
        output["memory_peak_kb"] = result.get("memory_peak_kb")
        output["memory_current_kb"] = result.get("memory_current_kb")

        # 5. Generate flowchart
        flow_result = generate_combined_flowchart(tree, "combined_flowchart")
        if flow_result["ok"]:
            output["combined_flowchart"] = flow_result["svg"]
            output["dot_url"] = flow_result["dot"]
            output["render_error"] = None
        else:
            output["combined_flowchart"] = None
            output["dot_url"] = flow_result.get("dot")
            output["render_error"] = flow_result.get("error")

    return render(request, "code_form.html", {"output": output, "code": code_text})

def generate_report(request):
    if request.method == "POST":
        code_text = request.POST.get("code", "")
        analysis = analyze_code_structure(code_text)
        queue = multiprocessing.Queue()
        p = multiprocessing.Process(target=run_user_code, args=(code_text, queue))
        p.start()
        p.join(10)
        if p.is_alive():
            p.terminate()
            return HttpResponse("Execution timed out!", status=408)
        result = queue.get()
        analysis.update(result)

        pdf_path = generate_pdf_report(analysis)
        if pdf_path and os.path.exists(pdf_path):
            return FileResponse(open(pdf_path, "rb"), content_type="application/pdf")
        return HttpResponse("Failed to generate report.", status=500)


# def generate_pdf_report(output_data):
#     """Generate a detailed PDF report for code analysis"""
#     try:
#         os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
#         file_path = os.path.join(settings.MEDIA_ROOT, f"report_{uuid.uuid4().hex}.pdf")
#         doc = SimpleDocTemplate(file_path, pagesize=A4)
#         styles = getSampleStyleSheet()
#         content = []

#         # Title
#         content.append(Paragraph("<b>Python Code Analyzer Report</b>", styles['Title']))
#         content.append(Spacer(1, 12))

#         # Execution Summary
#         if output_data.get("execution_output"):
#             content.append(Paragraph("<b>🖥 Runtime Output:</b>", styles['Heading2']))
#             content.append(Paragraph(output_data["execution_output"].replace("\n", "<br/>"), styles['Normal']))
#             content.append(Spacer(1, 12))

#         # Profiling Info
#         content.append(Paragraph("<b>📊 Profiling Information:</b>", styles['Heading2']))
#         data = [
#             ["Execution Time (s)", f"{output_data.get('time_taken', 0):.4f}"],
#             ["Current Memory (KB)", f"{output_data.get('memory_current_kb', 0):.2f}"],
#             ["Peak Memory (KB)", f"{output_data.get('memory_peak_kb', 0):.2f}"]
#         ]
#         table = Table(data, hAlign='LEFT')
#         table.setStyle(TableStyle([
#             ('BACKGROUND', (0,0), (-1,0), colors.lightblue),
#             ('BOX', (0,0), (-1,-1), 1, colors.black),
#             ('INNERGRID', (0,0), (-1,-1), 0.5, colors.grey)
#         ]))
#         content.append(table)
#         content.append(Spacer(1, 12))

#         # Code Structure
#         content.append(Paragraph("<b>🧠 Code Structure Analysis:</b>", styles['Heading2']))
#         struct_data = [
#             ["Functions", ", ".join(output_data.get("functions", [])) or "None"],
#             ["Loops", ", ".join(output_data.get("loops", [])) or "None"],
#             ["Conditionals", ", ".join(output_data.get("conditionals", [])) or "None"],
#             ["Function Calls", ", ".join(output_data.get("calls", [])) or "None"]
#         ]
#         table2 = Table(struct_data, hAlign='LEFT')
#         table2.setStyle(TableStyle([
#             ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
#             ('BOX', (0,0), (-1,-1), 1, colors.black),
#             ('INNERGRID', (0,0), (-1,-1), 0.5, colors.grey)
#         ]))
#         content.append(table2)
#         content.append(Spacer(1, 16))

#         # Flowchart
#         if output_data.get("combined_flowchart"):
#             svg_path = os.path.join(settings.MEDIA_ROOT, os.path.basename(output_data["combined_flowchart"]))
#             png_path = svg_path.replace(".svg", ".png")
#             os.system(f"magick convert {svg_path} {png_path}")  # Requires ImageMagick installed
#             if os.path.exists(png_path):
#                 content.append(Paragraph("<b>📈 Flowchart Visualization:</b>", styles['Heading2']))
#                 content.append(Image(png_path, width=400, height=400))
#                 content.append(Spacer(1, 16))

#         doc.build(content)
#         return file_path

#     except Exception as e:
#         print("Error generating PDF:", e)
#         return None
 # add this at top of file with your other imports

def generate_report(request):
    """
    Robust report generator:
      - reliable execution timing (child profiling + parent wall-clock fallback)
      - flowchart embedding with diagnostics and DOT fallback
      - structure summary with names + counts
      - friendly PDF layout
    """
    if request.method != "POST":
        return HttpResponse("Method not allowed", status=405)

    code_text = request.POST.get("code", "")

    # Parse code
    try:
        tree = ast.parse(code_text)
    except SyntaxError as e:
        return HttpResponse(f"Syntax error: {e}", status=400)

    # AST summary (basic)
    analysis = analyze_code_structure(code_text) or {}

    # Execute user code with profiling (child process) and measure wall-clock as fallback
    queue = multiprocessing.Queue()
    p = multiprocessing.Process(target=run_user_code, args=(code_text, queue))

    parent_start = time.time()
    p.start()
    p.join(10)
    parent_end = time.time()

    if p.is_alive():
        p.terminate()
        return HttpResponse("Execution timed out!", status=408)

    # Safe queue read (may raise if nothing sent)
    exec_result = {}
    try:
        exec_result = queue.get_nowait()
    except Exception:
        exec_result = {}

    # Ensure we have trustworthy timing
    child_time = exec_result.get("time_taken")
    if child_time is None:
        # fallback to parent measured wall-clock
        time_taken = parent_end - parent_start
        exec_result["time_taken"] = time_taken
    else:
        time_taken = child_time

    # Normalize memory fields to numeric or None
    for k in ("memory_peak_kb", "memory_current_kb"):
        if exec_result.get(k) is None:
            exec_result[k] = 0.0

    analysis.update({
        "execution_output": exec_result.get("output", ""),
        "execution_error": exec_result.get("error"),
        "time_taken": exec_result.get("time_taken"),
        "memory_peak_kb": exec_result.get("memory_peak_kb"),
        "memory_current_kb": exec_result.get("memory_current_kb"),
    })

    # Flowchart generation (uses your helper)
    flow_result = generate_combined_flowchart(tree, "combined_flowchart")

    # Enhanced structure counting: names + counts
    def detailed_structure(tree):
        funcs = []
        loop_counts = {"For": 0, "While": 0}
        cond_count = 0
        calls = {}

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                funcs.append(node.name)
            if isinstance(node, ast.For):
                loop_counts["For"] += 1
            if isinstance(node, ast.While):
                loop_counts["While"] += 1
            if isinstance(node, ast.If):
                cond_count += 1
            if isinstance(node, ast.Call):
                # get call name best-effort
                try:
                    if isinstance(node.func, ast.Name):
                        name = node.func.id
                    else:
                        name = to_source(node.func)
                except Exception:
                    name = type(node.func).__name__
                calls[name] = calls.get(name, 0) + 1

        return {
            "functions": funcs,
            "functions_count": len(funcs),
            "loop_counts": loop_counts,
            "loops_total": loop_counts["For"] + loop_counts["While"],
            "conditionals_count": cond_count,
            "calls": calls,
            "calls_count_total": sum(calls.values())
        }

    detailed = detailed_structure(tree)

    # Complexity heuristics (kept simple)
    def estimate_complexities(tree):
        # detect nested loop depth (conservative)
        def nesting_depth(node):
            maxd = 0
            for child in ast.iter_child_nodes(node):
                depth = 0
                if isinstance(child, (ast.For, ast.While)):
                    depth = 1 + nesting_depth(child)
                else:
                    depth = nesting_depth(child)
                if depth > maxd:
                    maxd = depth
            return maxd

        max_depth = 0
        for n in ast.walk(tree):
            if isinstance(n, (ast.For, ast.While)):
                max_depth = max(max_depth, 1 + nesting_depth(n))

        recursion = False
        func_names = set(detailed["functions"])
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in func_names:
                recursion = True

        if recursion:
            time_complexity = "Potential recursion — depends on recurrence; inspect recursive functions."
        else:
            if max_depth == 0:
                time_complexity = "O(1) — no loops detected"
            elif max_depth == 1:
                time_complexity = "O(n) — single-level loops"
            else:
                time_complexity = f"O(n^{max_depth}) — nested loops (depth={max_depth})"

        # space heuristic
        alloc_found = any(isinstance(n, (ast.List, ast.ListComp, ast.Dict, ast.Set, ast.DictComp, ast.SetComp))
                          for n in ast.walk(tree))
        space_complexity = "O(n) — dynamic collections detected" if alloc_found else "O(1) — no large persistent allocations detected"

        return time_complexity, space_complexity

    time_complexity, space_complexity = estimate_complexities(tree)

    # Build PDF with strong diagnostics & fallback if SVG embedding fails
    try:
        os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
        pdf_filename = f"code_analysis_report_{uuid.uuid4().hex}.pdf"
        pdf_path = os.path.join(settings.MEDIA_ROOT, pdf_filename)

        doc = SimpleDocTemplate(pdf_path, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
        styles = getSampleStyleSheet()
        pre_style = ParagraphStyle('monospace', parent=styles['Normal'], fontName='Courier', fontSize=8)

        content = []

        # Cover
        content.append(Paragraph("<b>Python Code Analysis Report</b>", styles['Title']))
        content.append(Spacer(1, 8))
        content.append(Paragraph(f"Generated: {pd.Timestamp.now()}", styles['Normal']))
        content.append(Paragraph(f"Report file: {pdf_filename}", styles['Normal']))
        content.append(Spacer(1, 12))

        # Profiling table (guaranteed numeric display)
        content.append(Paragraph("<b>Execution & Profiling</b>", styles['Heading2']))
        prof_table_data = [
            ["Execution Time (s)", f"{analysis.get('time_taken', 0):.6f}"],
            ["Peak Memory (KB)", f"{analysis.get('memory_peak_kb', 0):.2f}"],
            ["Current Memory (KB)", f"{analysis.get('memory_current_kb', 0):.2f}"],
            ["Runtime Error", analysis.get('execution_error') or "None"]
        ]
        prof_table = Table(prof_table_data, hAlign='LEFT', colWidths=[180, 320])
        prof_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f0f4f8')),
            ('BOX', (0,0), (-1,-1), 1, colors.black),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.grey),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        content.append(prof_table)
        content.append(Spacer(1, 10))

        # Complexity
        content.append(Paragraph("<b>Complexity (Heuristic)</b>", styles['Heading2']))
        content.append(Paragraph(f"<b>Time:</b> {time_complexity}", styles['Normal']))
        content.append(Paragraph(f"<b>Space:</b> {space_complexity}", styles['Normal']))
        content.append(Spacer(1, 10))

        # Detailed structure summary: names + counts
        content.append(Paragraph("<b>Code Structure (names & counts)</b>", styles['Heading2']))
        struct_rows = [
            ["Functions (count)", str(detailed['functions_count'])],
            ["Function names", ", ".join(detailed['functions']) or "None"],
            ["For loops (count)", str(detailed['loop_counts'].get('For', 0))],
            ["While loops (count)", str(detailed['loop_counts'].get('While', 0))],
            ["Total loops", str(detailed['loops_total'])],
            ["Conditionals (if) count", str(detailed['conditionals_count'])],
            ["Total calls", str(detailed['calls_count_total'])],

    # FIXED LINE — no backslashes, completely valid Python
    ["Top calls (name:count)",
     ", ".join([f"{k}:{v}" for k, v in sorted(detailed['calls'].items(), key=lambda x: -x[1])]) 
     or "None"
    ],
]

        struct_table = Table(struct_rows, hAlign='LEFT', colWidths=[180, 320])
        struct_table.setStyle(TableStyle([('BOX', (0,0), (-1,-1), 1, colors.black), ('INNERGRID', (0,0), (-1,-1), 0.5, colors.grey)]))
        content.append(struct_table)
        content.append(Spacer(1, 10))

        # Flowchart embedding with diagnostics & dot fallback
        content.append(Paragraph("<b>Flowchart</b>", styles['Heading2']))
        flow_notes = []
        flow_embedded = False

        if flow_result.get("ok"):
            svg_media_url = flow_result.get("svg")
            # svg_media_url might be a MEDIA_URL path; get local path by basename
            svg_name = os.path.basename(svg_media_url) if svg_media_url else None
            svg_local = os.path.join(settings.MEDIA_ROOT, svg_name) if svg_name else None

            # 1) Try svglib embed
            if svg_local and os.path.exists(svg_local):
                try:
                    from svglib.svglib import svg2rlg
                    drawing = svg2rlg(svg_local)
                    # optional scaling
                    w, h = getattr(drawing, 'width', None), getattr(drawing, 'height', None)
                    if w and h:
                        scale = min(1.0, 450.0 / float(w), 450.0 / float(h))
                        drawing.width = w * scale
                        drawing.height = h * scale
                        drawing.scale(scale, scale)
                    content.append(drawing)
                    content.append(Spacer(1, 6))
                    flow_embedded = True
                except Exception as e:
                    flow_notes.append(f"svglib embed failed: {e}")

            # 2) Try cairosvg conversion to PNG
            if not flow_embedded and svg_local and os.path.exists(svg_local):
                try:
                    import cairosvg
                    png_path = svg_local.replace('.svg', '.png')
                    cairosvg.svg2png(url=svg_local, write_to=png_path)
                    if os.path.exists(png_path):
                        img = Image(png_path, width=400, height=400)
                        content.append(img)
                        content.append(Spacer(1, 6))
                        flow_embedded = True
                except Exception as e:
                    flow_notes.append(f"cairosvg conversion failed: {e}")

            # 3) Try ImageMagick convert
            if not flow_embedded and svg_local and os.path.exists(svg_local):
                try:
                    import subprocess
                    png_path = svg_local.replace('.svg', '.png')
                    subprocess.run(['convert', svg_local, png_path], check=True)
                    if os.path.exists(png_path):
                        img = Image(png_path, width=400, height=400)
                        content.append(img)
                        content.append(Spacer(1, 6))
                        flow_embedded = True
                except Exception as e:
                    flow_notes.append(f"ImageMagick convert failed: {e}")

            # If still not embedded, include clear fallback: filepaths + .dot source (if available)
            if not flow_embedded:
                content.append(Paragraph(
                    "Flowchart SVG could not be embedded. The generated files are available in your media folder:",
                    styles['Normal']
                ))
                if svg_local:
                    content.append(Paragraph(f"SVG path: {svg_local}", styles['Normal']))
                dot_path = None
                try:
                    # we returned a dot URL in flow_result earlier; convert to local path
                    dot_media = flow_result.get("dot")
                    if dot_media:
                        dot_name = os.path.basename(dot_media)
                        dot_path = os.path.join(settings.MEDIA_ROOT, dot_name)
                        if os.path.exists(dot_path):
                            content.append(Paragraph(f".dot path: {dot_path}", styles['Normal']))
                            # include DOT source as preformatted fallback visualization
                            with open(dot_path, 'r', encoding='utf-8') as f:
                                dot_src = f.read()
                            content.append(Paragraph("<b>DOT source (fallback)</b>", styles['Normal']))
                            content.append(Preformatted(dot_src, pre_style))
                except Exception as e:
                    flow_notes.append(f"Could not read .dot fallback: {e}")

        else:
            # flow_result not ok — include diagnostic message
            content.append(Paragraph("Flowchart generation failed.", styles['Normal']))
            flow_notes.append(f"flow_result: {flow_result}")

        if flow_notes:
            content.append(Spacer(1, 6))
            content.append(Paragraph("<b>Flowchart diagnostics</b>", styles['Normal']))
            for note in flow_notes:
                content.append(Paragraph(f"Note: {note}", styles['Italic']))
            content.append(Spacer(1, 6))

        # Source code (preformatted)
        content.append(Paragraph("<b>Source Code</b>", styles['Heading2']))
        content.append(Preformatted(code_text, pre_style))
        content.append(Spacer(1, 8))

        # Runtime output
        content.append(Paragraph("<b>Runtime Output</b>", styles['Heading2']))
        out_text = analysis.get('execution_output') or "(no output)"
        if len(out_text) > 12000:
            out_text = out_text[:12000] + "\n... (truncated)"
        content.append(Preformatted(out_text, pre_style))
        content.append(Spacer(1, 8))

        # Footer note
        content.append(Paragraph(
            "<i>Report generated by Python Code Analyzer. Heuristic analyses are guidance — verify for production code.</i>",
            styles['Italic']
        ))

        # Build PDF
        doc.build(content)

        return FileResponse(open(pdf_path, 'rb'), content_type='application/pdf', as_attachment=True, filename=os.path.basename(pdf_path))

    except Exception as e:
        tb = traceback.format_exc()
        return HttpResponse(f"Failed to generate report: {e}\n{tb}", status=500)
