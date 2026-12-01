Python API for working with notebook files
==========================================

.. module:: nbformat

Reading and writing
-------------------

.. autofunction:: read

.. autofunction:: reads

The reading functions require you to pass the *as_version* parameter. Your
code should specify the notebook format that it knows how to work with: for
instance, if your code handles version 4 notebooks::

    nb = nbformat.read('path/to/notebook.ipynb', as_version=4)

This will automatically upgrade or downgrade notebooks in other versions of
the notebook format to the structure your code knows about.

.. autofunction:: write

.. autofunction:: writes

.. data:: NO_CONVERT

   This special value can be passed to the reading and writing functions, to
   indicate that the notebook should be loaded/saved in the format it's supplied.

.. data:: current_nbformat
          current_nbformat_minor

   These integers represent the current notebook format version that the
   nbformat module knows about.

NotebookNode objects
--------------------

The functions in this module work with :class:`NotebookNode` objects, which are
like dictionaries, but allow attribute access (``nb.cells``). The structure of
these objects matches the notebook format described in :doc:`format_description`.

.. autoclass:: NotebookNode

.. autofunction:: from_dict

Other functions
---------------

.. autofunction:: convert

.. autofunction:: validate

.. autoclass:: ValidationError

Constructing notebooks programmatically
---------------------------------------

.. module:: nbformat.v4

These functions return :class:`~.NotebookNode` objects with the necessary fields.

.. autofunction:: new_notebook

.. autofunction:: new_code_cell

.. autofunction:: new_markdown_cell

.. autofunction:: new_raw_cell

.. autofunction:: new_output

.. autofunction:: output_from_msg


Notebook signatures
-------------------

.. module:: nbformat.sign

This machinery is used by the notebook web application to record which notebooks
are *trusted*, and may show dynamic output as soon as they're loaded. See
:ref:`server:server_security` for more information.

.. autoclass:: NotebookNotary

   .. automethod:: sign

   .. automethod:: unsign

   .. automethod:: check_signature

   .. automethod:: trusted_cell_ids

   .. automethod:: mark_cells

   .. automethod:: check_cells

Scoped signatures
*****************

``sign``, ``unsign`` and ``check_signature`` accept an optional ``scope``
keyword argument, and :meth:`~NotebookNotary.trusted_cell_ids` looks up trust
within a scope. Scopes are non-empty strings (for example, a project
identifier) that isolate sets of signed notebooks from each other.

Scoped signing only accepts valid nbformat 4.5 notebooks whose cells all have
unique ids; invalid notebooks raise ``ValueError`` and are never repaired. A
code cell is trusted in a scope when a signed version in that scope has the
same top-level (non-``cells``) notebook content and the same cells from the
start of the notebook up to and including that cell. This keeps the prefix of
a notebook trusted after later cells are edited.

The top-level ``metadata.signature``, ``metadata.orig_nbformat`` and
``metadata.orig_nbformat_minor`` fields and each cell's
``metadata.trusted`` field are ignored when matching signatures; dictionary
key order is ignored as well, while values, types and list order are
significant.

Multiline strings are compared after joining: a list of lines and the text
it concatenates to are the same content. This applies to cell ``source``,
stream output ``text``, attachments and the MIME data of
``display_data``/``execute_result`` outputs, so re-saving a notebook with a
different line wrapping does not lose trust. Data of the
``application/json`` and ``application/*+json`` MIME types is compared as
JSON values instead: arrays keep their type and order, and object key order
is not significant. Signing the same content again, in any wrapping, still
records a single version.

Unsigning a notebook removes the current signature for its content together
with any older record the notebook still verifies against, in a single
transaction; versions signed for other content, and the prefixes they
support, are left untouched.

:func:`nbformat.read` and :func:`nbformat.reads` accept ``notary`` and
``scope`` keyword arguments. When both are given (only together, and only with
``as_version=nbformat.NO_CONVERT``), every code cell's ``metadata.trusted``
flag is reset from the scope's signed versions: trusted cells are marked
``True`` and all other code cells ``False``.

.. _scoped_signature_compatibility:

Compatibility with older signature databases
********************************************

Existing SQLite databases open directly; no migration is needed, and the
database still only stores HMAC digests, never notebook content.

Scoped signatures written before multiline joining was introduced remain
valid: a notebook verifies against such a record when its content matches
either exactly as stored or after joining multiline strings. When reading
with ``notary`` and ``scope``, the file's stored representation is checked
as well, so records provable from the file itself still count. A record
whose signed line wrapping no longer matches the notebook, and cannot be
reproduced by joining, cannot be verified anymore; sign the notebook once
with the current version to store a wrapping-independent signature.

Signatures in the unscoped ``nbsignatures`` table are unaffected: the
legacy whole-notebook hash never depended on line wrapping.

.. _pluggable_signature_store:

Signature storage
*****************

Signatures are stored using a pluggable :class:`SignatureStore` subclass. To
implement your own, override the methods below and configure
``NotebookNotary.store_factory``.

.. autoclass:: SignatureStore

   .. automethod:: store_signature

   .. automethod:: remove_signature

   .. automethod:: check_signature

   .. automethod:: close

By default, :class:`NotebookNotary` will use an SQLite based store if SQLite
bindings are available, and an in-memory store otherwise.

.. autoclass:: SQLiteSignatureStore

.. autoclass:: MemorySignatureStore
