"""Opt-in legacy AT-SPI receipt adapter used by the Unicode benchmark."""

# Source attribution: stablyai/orca, pinned revision e931d28.
# The receipt behavior is adapted from native/computer-use-linux/runtime.py.
#
# MIT License
#
# Copyright (c) 2026 Lovecast Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import re

from nytro.stdlib.text import has_supplementary_or


_PIN_RE = re.compile(r"(^|[^a-z0-9])pin([^a-z0-9]|$)")


def make_legacy_receipt(Atspi, literal, first_descendant, has_state, original_receipt):
    """Build a fail-closed receipt function for AT-SPI without document selection.

    Capability selection happens once here. Any document-aware or uncertain
    setup delegates to the source receipt implementation before reading a node.
    """
    try:
        document_api = getattr(Atspi, "Document", None)
        text_api = getattr(Atspi, "Text")
        state_type = getattr(Atspi, "StateType")
        focused_state = state_type.FOCUSED
        protected_state = state_type.PROTECTED
        editable_state = state_type.EDITABLE
        if text_api is None or focused_state is None or protected_state is None or editable_state is None:
            return original_receipt
        dynamic_selection = callable(getattr(Atspi, "get_text_selections", None)) or callable(
            getattr(text_api, "get_text_selections", None)
        )
    except Exception:
        return original_receipt
    if document_api is not None or dynamic_selection:
        return original_receipt

    def receipt(window, value):
        if not literal(value):
            return None
        if window is None:
            return None

        try:
            root_states = window.get_state_set()
        except Exception:
            root_states = None
        try:
            root_focused = root_states is not None and bool(root_states.contains(focused_state))
        except Exception:
            root_focused = False
        if root_focused:
            node = window
        else:
            try:
                node = first_descendant(
                    window,
                    lambda candidate: False
                    if candidate is window
                    else has_state(candidate, focused_state),
                )
            except Exception:
                return None
            if node is None:
                return None

        # Keep the source guard order: role, name, accessible id, labels, states.
        try:
            role = node.get_role_name()
            name = node.get_name()
            accessible_id = node.get_accessible_id()
        except Exception:
            return None
        try:
            label = f"{(role or '')!s} {(name or '')!s} {(accessible_id or '')!s}".lower()
        except Exception:
            return None
        if (
            "password" in label
            or "passcode" in label
            or "secret" in label
            or "one-time code" in label
            or "verification code" in label
            or ("pin" in label and _PIN_RE.search(label))
        ):
            return None

        try:
            protected_states = node.get_state_set()
            if protected_states is None or protected_states.contains(protected_state):
                return None
            editable_states = node.get_state_set()
            if editable_states is None or not editable_states.contains(editable_state):
                return None
        except Exception:
            return None

        try:
            text = node.get_text_iface()
            if text is None:
                return None
        except Exception:
            return None
        try:
            caret = text_api.get_caret_offset(text)
        except Exception:
            caret = -1
        try:
            start = end = int(-1 if caret is None else caret)
        except Exception:
            return None
        try:
            selection_count = text_api.get_n_selections(text)
        except Exception:
            selection_count = None
        try:
            if selection_count != 0:
                if selection_count != 1:
                    return None
                selection = text_api.get_selection(text, 0)
                if selection is None:
                    return None
                start = selection.start_offset
                end = selection.end_offset
                if not 0 <= start < end:
                    return None
            if start < 0:
                return None
        except Exception:
            return None
        try:
            count = text_api.get_character_count(text)
            if count is None or count < 0 or end > count:
                return None
        except Exception:
            return None
        try:
            original = text_api.get_text(text, 0, count)
            if original is None or len(original) != count:
                return None
        except Exception:
            return None
        try:
            if start == end:
                if "\ufffc" in original:
                    return None
            elif has_supplementary_or(original, "\ufffc"):
                return None
            return node, text, original[:start] + value + original[end:], start + len(value)
        except Exception:
            return None

    return receipt
