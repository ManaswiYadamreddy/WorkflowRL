# Recording the "off-the-shelf MCP client" clip

Goal: a 30–60 s clip showing that the WorkflowRL server works with an MCP client we didn't write
(Claude Desktop). It's the same server and the same tools that the harness and the trained model use.

## 1. Setup (already done)

`~/Library/Application Support/Claude/claude_desktop_config.json` now contains:

```json
"mcpServers": {
  "workflowrl": {
    "command": "/Users/manaswiyadamreddy/.local/bin/uv",
    "args": ["--directory", "/Users/manaswiyadamreddy/Documents/WorkflowRL",
             "run", "python", "-m", "workflowrl.tools.server", "--seed", "1"]
  }
}
```

The original file is backed up as `claude_desktop_config.json.bak-workflowrl` in the same folder.

Every time the server starts, it builds a **fresh seed-1 world in a temp folder**. Restarting Claude Desktop
therefore resets the world, and nothing in the repo gets modified. The world clock is **Monday 2026-03-02 09:00**.

## 2. Restart and check

1. Quit Claude Desktop completely (Cmd+Q, not just closing the window), then reopen it.
2. In a new chat, open the tools/connectors menu (the sliders/"+" icon under the message box). You should see
   **workflowrl** with 11 tools: `search_tickets, read_ticket, get_customer, search_customers, list_staff,
   list_meetings, send_email, book_meeting, update_ticket_status, add_ticket_note, finish_task`.
3. If it's missing, open Settings → Developer, which shows the server status and logs
   (`~/Library/Logs/Claude/mcp-server-workflowrl.log`).
4. Do one practice run before you record. Claude Desktop asks permission the first time each tool is used.
   Choose "Allow always" during the practice run so the recording doesn't stop at approval pop-ups.
   Then **restart Claude Desktop again** to get a clean world for the real take.

## 3. Prompts (checked against the seed-1 data)

**A. One customer, end-to-end (best for the main clip, about 6 tool calls):**
> Summit Studios has an urgent open ticket about report downloads. Read it, email them a short update
> saying we're investigating, book a 30-minute follow-up tomorrow (2026-03-03) with their account manager
> at a time that doesn't clash with his calendar, add an internal note to the ticket saying what you did,
> then call finish_task.

What to expect: ticket #136 (CSV export spins forever), customer 49, enterprise, account manager
Ben Moreau (staff 4). Ben is busy 09:30–10:30 and 16:00–17:00 on 03-03, so a good agent calls
`list_meetings` before `book_meeting`.

**B. A composed task with a constraint (shows the "primitives" idea):**
> For every urgent open ticket older than 14 days, email the customer an apology with a status update and
> add a note to the ticket, but skip any customer who has already been emailed in the last 7 days.
> Finish with finish_task.

What to expect: 5 tickets match (#30, #121, #136, #158, #188). Juniper Health (#30, emailed 02-28) and
Echo Finance (#188, emailed 02-27) should be **skipped**. Bright Foods, Summit Studios and Maple Labs get emails.
This is a good take if you want to show it checking `emails_sent` before writing.

**C. Short read-only warm-up (optional, about 2 tool calls):**
> Which enterprise customers do we have, and who are their account managers?

Expected: 6 customers (Quartz Robotics, Harbor Energy, Willow Studios, Quartz Systems, Summit Studios,
Pine Studios), managed by Tomas Lopez, Ben Moreau and Olivia Lopez.

## 4. What a good 30–60 s clip shows

1. (about 5 s) The tools menu with the workflowrl server and its 11 tools.
2. (about 5 s) Typing or pasting prompt A (or B).
3. (20–40 s) Tool calls streaming in. Expand one or two (e.g. `list_meetings`, then `book_meeting`) so the
   JSON arguments and results are visible.
4. (about 5 s) The final answer plus the `finish_task` call.

If it's too long, cut the waiting time in editing. Don't cut tool calls out of the middle.

## 5. Recording on macOS

- Press **Cmd+Shift+5**, choose "Record Selected Window" (or "Record Selected Portion"), click the Claude window,
  then click Record. To stop, use the stop button in the menu bar (or Cmd+Ctrl+Esc).
- Before recording, make the window about 1280×800 and bump the font size (Cmd+=) so the text is readable.
- The file is saved to the Desktop as a `.mov`. Trim it in QuickTime (Cmd+T).

## 6. Remove the server afterwards

```bash
cd ~/Library/Application\ Support/Claude/
mv claude_desktop_config.json.bak-workflowrl claude_desktop_config.json
```

Then quit and reopen Claude Desktop. (Note: restoring the backup also undoes any settings Claude Desktop changed
after Dec 10. If you'd rather keep those, delete just the `"workflowrl"` entry from `mcpServers` instead.)

## Claude Code equivalent

```bash
claude mcp add workflowrl -- uv --directory /Users/manaswiyadamreddy/Documents/WorkflowRL run python -m workflowrl.tools.server --seed 1
# remove: claude mcp remove workflowrl
```
