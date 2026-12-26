"""Optional foreground stdio transport. No shell commands, listening ports or registration."""

import argparse
import sys
from pathlib import Path

import raylab
from raylab_ai import project as api
from raylab_ai.schema import text, integer, obj, one, mapping

VERSION = '2025-06-18'
DESCRIPTIONS = {
    'devices': 'List CPU and GPU devices available to RayLab.',
    'schema': 'Return the strict JSON Schema of a project, recipe or task.',
    'inspect': 'Read a project, recipe, mesh or STEP. Set part to list CAD faces for one solid.',
    'draft': 'Create a new strict JSON project, recipe or job under runs/. Never overwrites a file.',
    'validate': 'Check paths, mesh, assignments, geometry and sampling limits before running.',
    'create': 'Build a portable desktop project from STEP, NPZ, project JSON or a recipe.',
    'run': 'Run one engineering project or recipe. Inspect status and uncertainty before ranking.',
    'sweep': 'Screen a finite Cartesian grid. Use max_new to bound work per invocation.',
    'optimize': 'Search a bounded design space and verify finalists using independent seeds.',
    'resume': 'Resume a matching job from completed evaluations in its own output directory.',
    'compare': 'Compare two full runs with identical measurement and source settings.',
    'status': 'Read job state or a numerical run summary from a result directory.',
}


def definitions():
    out = {}
    for k, desc in DESCRIPTIONS.items():
        props = {} if k in ('devices', 'schema') else {'path': text}
        if k in ('run', 'create', 'sweep', 'optimize', 'resume'):
            props['out'] = text
        if k == 'draft':
            props['document'] = {'type': 'object'}
        if k == 'compare':
            props['other'] = text
        if k == 'schema':
            props['other'] = one('project', 'recipe', 'task')
        required = list(props)
        if k == 'inspect':
            props['part'] = integer()
        if k == 'run':
            props['backend'] = api.schema.hardware['backend']
        if k in ('create', 'validate', 'run'):
            props['changes'] = mapping(dict(type=['number', 'boolean', 'string', 'array']))
        if k in ('sweep', 'optimize', 'resume'):
            props['max_new'] = integer(1, 512)
        out['raylab_' + k] = dict(name='raylab_' + k, description=desc, inputSchema=obj(props, required))
    return out


TOOLS = definitions()


def invoke(root, name, args):
    from jsonschema import Draft202012Validator

    Draft202012Validator(TOOLS[name]['inputSchema']).validate(args)
    cmd = name.removeprefix('raylab_')
    kw = dict(args)
    for k in ('path', 'out', 'other'):
        if k not in kw or cmd == 'schema':
            continue
        p = api.ref(root, kw[k])
        if k == 'out' or cmd == 'draft':
            # Writes are limited to a new run, except for a matching job resume.
            if not p.is_relative_to(root / 'runs') or p == root / 'runs':
                raise ValueError('输出目录与新建 JSON 须位于 runs/ 下')
        kw[k] = p
    if cmd == 'status':
        folder = kw['path']
        if (folder / 'result.json').is_file():
            return raylab.runner.completed(folder)['summary']
        state = api.read(folder / 'state.json')
        return dict(
            status=state['status'],
            completed=len(state['completed']),
            summary=api.read(folder / 'summary.json') if (folder / 'summary.json').exists() else None,
        )
    if cmd in ('optimize', 'sweep', 'resume'):
        kw.setdefault('max_new', 2)
    result = raylab.execute(cmd, **kw)
    for key in ('project', 'result', 'output', 'path'):
        if key in result and Path(result[key]).is_absolute():
            result[key] = api.checked(result[key]).relative_to(root).as_posix()
    return result


def serve(root, stream, output):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('工作区不是目录')
    token = api.sandbox.set(root)
    stage = 0
    try:
        for line in stream:
            request_id = None

            def reply(**fields):
                print(api.encode(dict(jsonrpc='2.0', id=request_id, **fields)), file=output, flush=True)

            def error(code, message):
                reply(error=dict(code=code, message=message))

            try:
                msg = api.parse(line)
            except ValueError:
                error(-32700, 'Parse error')
                continue
            if (
                not isinstance(msg, dict)
                or msg.get('jsonrpc') != '2.0'
                or not isinstance(msg.get('method'), str)
            ):
                error(-32600, 'Invalid Request')
                continue
            request_id = msg.get('id')
            method = msg['method']
            params = msg.get('params', {})
            if 'id' not in msg:
                if method == 'notifications/initialized' and stage == 1:
                    stage = 2
                continue
            if not isinstance(params, dict):
                error(-32602, 'Invalid params')
            elif method == 'ping':
                reply(result={})
            elif method == 'initialize' and stage == 0:
                stage = 1
                reply(
                    result=dict(
                        protocolVersion=VERSION,
                        capabilities=dict(tools=dict(listChanged=False)),
                        serverInfo=dict(name='raylab', version='2.0.0'),
                        instructions='Use paths relative to the workspace. Write only to runs/. Check status and use resume for paused jobs.',
                    )
                )
            elif stage != 2:
                error(-32600, 'Complete initialize and notifications/initialized first')
            elif method == 'tools/list':
                reply(result=dict(tools=list(TOOLS.values())))
            elif method == 'tools/call':
                name = params.get('name')
                if not isinstance(name, str) or name not in TOOLS:
                    error(-32602, 'Unknown tool')
                    continue
                try:
                    value = invoke(root, name, params.get('arguments', {}))
                    reply(
                        result=dict(
                            isError=False,
                            structuredContent=value,
                            content=[dict(type='text', text=api.encode(value))],
                        )
                    )
                except Exception as exc:
                    reply(
                        result=dict(
                            isError=True,
                            content=[
                                dict(
                                    type='text',
                                    text=api.encode(dict(type=type(exc).__name__, message=str(exc)[:1200])),
                                )
                            ],
                        )
                    )
            else:
                error(-32601, 'Method not found')
    finally:
        api.sandbox.reset(token)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root', type=Path, required=True)
    sys.stdin.reconfigure(encoding='utf8')
    sys.stdout.reconfigure(encoding='utf8')
    serve(cli.parse_args().root, sys.stdin, sys.stdout)
